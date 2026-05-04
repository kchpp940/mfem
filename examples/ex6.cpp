//                                MFEM Example 6
//
// Compile with: make ex6
//
// Sample runs:  ex6 -m ../data/square-disc.mesh -o 1
//               ex6 -m ../data/square-disc.mesh -o 2
//               ex6 -m ../data/square-disc-nurbs.mesh -o 2
//               ex6 -m ../data/star.mesh -o 3
//               ex6 -m ../data/escher.mesh -o 2
//               ex6 -m ../data/fichera.mesh -o 2
//               ex6 -m ../data/disc-nurbs.mesh -o 2
//               ex6 -m ../data/ball-nurbs.mesh
//               ex6 -m ../data/pipe-nurbs.mesh
//               ex6 -m ../data/star-surf.mesh -o 2
//               ex6 -m ../data/square-disc-surf.mesh -o 2
//               ex6 -m ../data/amr-quad.mesh
//               ex6 -m ../data/inline-segment.mesh -o 1 -md 100
//
// AMR Quality Diagnostic sample runs:
//               ex6 -m ../data/star.mesh -diagnostic
//               ex6 -m ../data/star.mesh -diagnostic -strict
//               ex6 -m ../data/star.mesh -diagnostic -diagnostic-level 2
//
// AMR Strict Mode with custom thresholds (for testing failure):
//               ex6 -m ../data/star.mesh -diagnostic -strict -max-dof-growth 2.0
//               ex6 -m ../data/star.mesh -diagnostic -strict -max-aspect-ratio 1.5
//               ex6 -m ../data/star.mesh -diagnostic -strict -max-iter-increase 2
//
// Device sample runs:
//               ex6 -pa -d cuda
//               ex6 -pa -d occa-cuda
//               ex6 -pa -d raja-omp
//               ex6 -pa -d ceed-cpu
//             * ex6 -pa -d ceed-cuda
//               ex6 -pa -d ceed-cuda:/gpu/cuda/shared
//
// Description:  This is a version of Example 1 with a simple adaptive mesh
//               refinement loop. The problem being solved is again the Poisson
//               equation -Delta u = 1 with homogeneous Dirichlet boundary
//               conditions. The problem is solved on a sequence of meshes which
//               are locally refined in a conforming (triangles, tetrahedrons)
//               or non-conforming (quadrilaterals, hexahedra) manner according
//               to a simple ZZ error estimator.
//
//               The example demonstrates MFEM's capability to work with both
//               conforming and nonconforming refinements, in 2D and 3D, on
//               linear, curved and surface meshes. Interpolation of functions
//               from coarse to fine meshes, as well as persistent GLVis
//               visualization are also illustrated.
//
//               This example also demonstrates the AMR Quality Diagnostic
//               capability, which can be enabled with the -diagnostic flag.
//               The diagnostic provides statistics on:
//               - Mesh element quality (aspect ratio, skewness, volume)
//               - Local error indicators
//               - Boundary region refinement ratio
//               - Degrees of freedom (DOF) changes
//               - Solver convergence behavior
//
//               We recommend viewing Example 1 before viewing this example.

#include "mfem.hpp"
#include <fstream>
#include <iostream>

using namespace std;
using namespace mfem;

int main(int argc, char *argv[])
{
   // 1. Parse command-line options.
   const char *mesh_file = "../data/star.mesh";
   int order = 1;
   bool pa = false;
   const char *device_config = "cpu";
   int max_dofs = 50000;
   bool LSZZ = false;
   bool visualization = true;
   bool amr_diagnostic = false;
   bool strict_mode = false;
   int diagnostic_level = 1;

   // Strict mode thresholds (default values from AMRDiagnosticConfig)
   double max_allowed_aspect_ratio = 50.0;
   double max_poor_quality_fraction = 0.1;
   double max_dof_growth_per_step = 5.0;
   int max_iteration_increase = 50;
   double poor_quality_threshold = 10.0;

   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh",
                  "Mesh file to use.");
   args.AddOption(&order, "-o", "--order",
                  "Finite element order (polynomial degree).");
   args.AddOption(&pa, "-pa", "--partial-assembly", "-no-pa",
                  "--no-partial-assembly", "Enable Partial Assembly.");
   args.AddOption(&device_config, "-d", "--device",
                  "Device configuration string, see Device::Configure().");
   args.AddOption(&max_dofs, "-md", "--max-dofs",
                  "Stop after reaching this many degrees of freedom.");
   args.AddOption(&LSZZ, "-ls", "--ls-zz", "-no-ls",
                  "--no-ls-zz",
                  "Switch to least-squares ZZ estimator.");
   args.AddOption(&visualization, "-vis", "--visualization", "-no-vis",
                  "--no-visualization",
                  "Enable or disable GLVis visualization.");
   args.AddOption(&amr_diagnostic, "-diagnostic", "-no-diagnostic",
                  "--no-diagnostic",
                  "Enable AMR quality diagnostic reporting.");
   args.AddOption(&strict_mode, "-strict", "-no-strict",
                  "--no-strict",
                  "Enable strict mode: fail if quality thresholds are exceeded. "
                  "Requires -diagnostic.");
   args.AddOption(&diagnostic_level, "-diagnostic-level",
                  "Diagnostic output level: 0=none, 1=summary (default), 2=detailed.");

   // Strict mode threshold options
   args.AddOption(&max_allowed_aspect_ratio, "-max-aspect-ratio",
                  "Strict mode: maximum allowed element aspect ratio (default: 50.0). "
                  "Use with -strict.");
   args.AddOption(&max_poor_quality_fraction, "-max-poor-quality-fraction",
                  "Strict mode: maximum fraction of poor quality elements "
                  "(default: 0.1 = 10%). Use with -strict.");
   args.AddOption(&max_dof_growth_per_step, "-max-dof-growth",
                  "Strict mode: maximum DOF growth factor per AMR step (default: 5.0). "
                  "Use with -strict. Use small values like 2.0 to trigger failures "
                  "for testing.");
   args.AddOption(&max_iteration_increase, "-max-iter-increase",
                  "Strict mode: maximum solver iteration increase per AMR step "
                  "(default: 50). Use with -strict.");
   args.AddOption(&poor_quality_threshold, "-poor-quality-threshold",
                  "Threshold for counting 'poor quality' elements based on aspect "
                  "ratio (default: 10.0). Elements with aspect ratio > this value "
                  "are counted as poor quality.");

   args.Parse();
   if (!args.Good())
   {
      args.PrintUsage(cout);
      return 1;
   }
   args.PrintOptions(cout);

   // 2. Enable hardware devices such as GPUs, and programming models such as
   //    CUDA, OCCA, RAJA and OpenMP based on command line options.
   Device device(device_config);
   device.Print();

   // 3. Read the mesh from the given mesh file. We can handle triangular,
   //    quadrilateral, tetrahedral, hexahedral, surface and volume meshes with
   //    the same code.
   Mesh mesh(mesh_file, 1, 1);
   int dim = mesh.Dimension();
   int sdim = mesh.SpaceDimension();

   // 4. Since a NURBS mesh can currently only be refined uniformly, we need to
   //    convert it to a piecewise-polynomial curved mesh. First we refine the
   //    NURBS mesh a bit more and then project the curvature to quadratic Nodes.
   if (mesh.NURBSext)
   {
      for (int i = 0; i < 2; i++)
      {
         mesh.UniformRefinement();
      }
      mesh.SetCurvature(2);
   }

   // 5. Define a finite element space on the mesh. The polynomial order is
   //    one (linear) by default, but this can be changed on the command line.
   H1_FECollection fec(order, dim);
   FiniteElementSpace fespace(&mesh, &fec);

   // 6. As in Example 1, we set up bilinear and linear forms corresponding to
   //    the Poisson problem -\Delta u = 1. We don't assemble the discrete
   //    problem yet, this will be done in the main loop.
   BilinearForm a(&fespace);
   if (pa)
   {
      a.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      a.SetDiagonalPolicy(Operator::DIAG_ONE);
   }
   LinearForm b(&fespace);

   ConstantCoefficient one(1.0);
   ConstantCoefficient zero(0.0);

   BilinearFormIntegrator *integ = new DiffusionIntegrator(one);
   a.AddDomainIntegrator(integ);
   b.AddDomainIntegrator(new DomainLFIntegrator(one));

   // 7. The solution vector x and the associated finite element grid function
   //    will be maintained over the AMR iterations. We initialize it to zero.
   GridFunction x(&fespace);
   x = 0.0;

   // 8. All boundary attributes will be used for essential (Dirichlet) BC.
   MFEM_VERIFY(mesh.bdr_attributes.Size() > 0,
               "Boundary attributes required in the mesh.");
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;

   // 9. Connect to GLVis.
   char vishost[] = "localhost";
   int  visport   = 19916;
   socketstream sol_sock;
   if (visualization)
   {
      sol_sock.open(vishost, visport);
   }

   // 10. Set up an error estimator. Here we use the Zienkiewicz-Zhu estimator
   //     that uses the ComputeElementFlux method of the DiffusionIntegrator to
   //     recover a smoothed flux (gradient) that is subtracted from the element
   //     flux to get an error indicator. We need to supply the space for the
   //     smoothed flux: an (H1)^sdim (i.e., vector-valued) space is used here.
   ErrorEstimator *estimator{nullptr};

   if (LSZZ)
   {
      estimator = new LSZienkiewiczZhuEstimator(*integ, x);
      if (dim == 3 && mesh.GetElementType(0) != Element::HEXAHEDRON)
      {
         dynamic_cast<LSZienkiewiczZhuEstimator *>
         (estimator)->SetTichonovRegularization();
      }
   }
   else
   {
      auto flux_fes = new FiniteElementSpace(&mesh, &fec, sdim);
      estimator = new ZienkiewiczZhuEstimator(*integ, x, flux_fes);
      dynamic_cast<ZienkiewiczZhuEstimator *>(estimator)->SetAnisotropic();
   }

   // 11. A refiner selects and refines elements based on a refinement strategy.
   //     The strategy here is to refine elements with errors larger than a
   //     fraction of the maximum element error. Other strategies are possible.
   //     The refiner will call the given error estimator.
   ThresholdRefiner refiner(*estimator);
   refiner.SetTotalErrorFraction(0.7);

   // 11b. Set up AMR Quality Diagnostic if enabled.
   AMRQualityDiagnostic diagnostic;
   AMRDiagnosticConfig diag_config;
   if (amr_diagnostic)
   {
      diag_config.print_level = diagnostic_level;
      diag_config.strict_mode = strict_mode;

      // Apply custom strict mode thresholds if specified
      diag_config.max_allowed_aspect_ratio = max_allowed_aspect_ratio;
      diag_config.max_poor_quality_fraction = max_poor_quality_fraction;
      diag_config.max_dof_growth_per_step = max_dof_growth_per_step;
      diag_config.max_iteration_increase = max_iteration_increase;
      diag_config.poor_quality_aspect_ratio_threshold = poor_quality_threshold;

      diagnostic.SetConfig(diag_config);
      if (strict_mode)
      {
         cout << "\n========================================================================" << endl;
         cout << "           AMR Quality Diagnostic: Strict Mode Enabled" << endl;
         cout << "========================================================================" << endl;
         cout << "  Max allowed aspect ratio:     " << max_allowed_aspect_ratio << endl;
         cout << "  Max poor quality fraction:    " << max_poor_quality_fraction << endl;
         cout << "  Max DOF growth per step:      " << max_dof_growth_per_step << endl;
         cout << "  Max iteration increase:       " << max_iteration_increase << endl;
         cout << "  Poor quality threshold (AR):  " << poor_quality_threshold << endl;
         cout << "========================================================================" << endl;
         cout << "  Solve will terminate if any of the above thresholds are exceeded." << endl;
         cout << "========================================================================" << endl;
         cout << endl;
      }
   }

   int solver_iterations_before = 0;
   int solver_iterations_after = 0;

   // 12. The main AMR loop. In each iteration we solve the problem on the
   //     current mesh, visualize the solution, and refine the mesh.
   for (int it = 0; ; it++)
   {
      int cdofs = fespace.GetTrueVSize();
      cout << "\nAMR iteration " << it << endl;
      cout << "Number of unknowns: " << cdofs << endl;

      // 12b. Record pre-AMR quality metrics if diagnostic is enabled.
      if (amr_diagnostic)
      {
         diagnostic.RecordBeforeAMR(mesh, &fespace, estimator);
         if (solver_iterations_before > 0)
         {
            diagnostic.RecordSolverBeforeSolve(solver_iterations_before);
         }
      }

      // 13. Assemble the right-hand side.
      b.Assemble();

      // 14. Set Dirichlet boundary values in the GridFunction x.
      //     Determine the list of Dirichlet true DOFs in the linear system.
      Array<int> ess_tdof_list;
      x.ProjectBdrCoefficient(zero, ess_bdr);
      fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

      // 15. Assemble the stiffness matrix.
      a.Assemble();

      // 16. Create the linear system: eliminate boundary conditions, constrain
      //     hanging nodes and possibly apply other transformations. The system
      //     will be solved for true (unconstrained) DOFs only.
      OperatorPtr A;
      Vector B, X;

      const int copy_interior = 1;
      a.FormLinearSystem(ess_tdof_list, x, b, A, X, B, copy_interior);

      // 17. Solve the linear system A X = B.
      solver_iterations_after = 0;
      if (!pa)
      {
#ifndef MFEM_USE_SUITESPARSE
         // Use a simple symmetric Gauss-Seidel preconditioner with CG.
         GSSmoother M((SparseMatrix&)(*A));
         if (amr_diagnostic)
         {
            CGSolver cg;
            cg.SetPreconditioner(M);
            cg.SetOperator(*A);
            cg.SetRelTol(1e-12);
            cg.SetAbsTol(0.0);
            cg.SetMaxIter(200);
            cg.SetPrintLevel(0);
            cg.Mult(B, X);
            solver_iterations_after = cg.GetNumIterations();
         }
         else
         {
            PCG(*A, M, B, X, 3, 200, 1e-12, 0.0);
         }
#else
         // If MFEM was compiled with SuiteSparse, use UMFPACK to solve the system.
         UMFPackSolver umf_solver;
         umf_solver.Control[UMFPACK_ORDERING] = UMFPACK_ORDERING_METIS;
         umf_solver.SetOperator(*A);
         umf_solver.Mult(B, X);
         solver_iterations_after = 1;
#endif
      }
      else // Diagonal preconditioning in partial assembly mode.
      {
         OperatorJacobiSmoother M(a, ess_tdof_list);
         if (amr_diagnostic)
         {
            CGSolver cg;
            cg.SetPreconditioner(M);
            cg.SetOperator(*A);
            cg.SetRelTol(1e-12);
            cg.SetAbsTol(0.0);
            cg.SetMaxIter(2000);
            cg.SetPrintLevel(0);
            cg.Mult(B, X);
            solver_iterations_after = cg.GetNumIterations();
         }
         else
         {
            PCG(*A, M, B, X, 3, 2000, 1e-12, 0.0);
         }
      }

      if (amr_diagnostic && solver_iterations_after > 0)
      {
         cout << "  Solver iterations: " << solver_iterations_after << endl;
      }
      solver_iterations_before = solver_iterations_after;

      // 18. After solving the linear system, reconstruct the solution as a
      //     finite element GridFunction. Constrained nodes are interpolated
      //     from true DOFs (it may therefore happen that x.Size() >= X.Size()).
      a.RecoverFEMSolution(X, b, x);

      // 19. Send solution by socket to the GLVis server.
      if (visualization && sol_sock.good())
      {
         sol_sock.precision(8);
         sol_sock << "solution\n" << mesh << x << flush;
      }

      if (cdofs > max_dofs)
      {
         cout << "Reached the maximum number of dofs. Stop." << endl;
         break;
      }

      // 20. Call the refiner to modify the mesh. The refiner calls the error
      //     estimator to obtain element errors, then it selects elements to be
      //     refined and finally it modifies the mesh. The Stop() method can be
      //     used to determine if a stopping criterion was met.
      //
      // 20b. If diagnostic is enabled, get the marked elements before refining.
      Array<Refinement> marked_elements;
      if (amr_diagnostic)
      {
         refiner.MarkWithoutRefining(mesh, marked_elements);
         if (marked_elements.Size() == 0)
         {
            cout << "Stopping criterion satisfied. Stop." << endl;
            break;
         }
      }

      refiner.Apply(mesh);
      if (refiner.Stop())
      {
         cout << "Stopping criterion satisfied. Stop." << endl;
         break;
      }

      // 20c. Record post-AMR quality metrics and print report if diagnostic is enabled.
      if (amr_diagnostic)
      {
         diagnostic.RecordAfterAMR(mesh, &fespace, estimator,
                                   (marked_elements.Size() > 0) ? &marked_elements : nullptr);
         if (solver_iterations_after > 0)
         {
            diagnostic.RecordSolverAfterSolve(solver_iterations_after);
         }

         if (diagnostic_level >= 2)
         {
            diagnostic.PrintReport();
         }
         else if (diagnostic_level >= 1)
         {
            diagnostic.PrintShortReport();
         }

         if (strict_mode)
         {
            diagnostic.CheckStrictMode();
            if (!diagnostic.GetLastResult().passed)
            {
               cerr << "\n*** AMR Quality Diagnostic Check FAILED ***\n";
               cerr << "Reason: " << diagnostic.GetFailureReason() << "\n\n";
               delete estimator;
               return 2;
            }
         }
      }

      // 21. Update the space to reflect the new state of the mesh. Also,
      //     interpolate the solution x so that it lies in the new space but
      //     represents the same function. This saves solver iterations later
      //     since we'll have a good initial guess of x in the next step.
      //     Internally, FiniteElementSpace::Update() calculates an
      //     interpolation matrix which is then used by GridFunction::Update().
      fespace.Update();
      x.Update();

      // 22. Inform also the bilinear and linear forms that the space has
      //     changed.
      a.Update();
      b.Update();
   }

   delete estimator;
   return 0;
}
