// Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#include "unit_tests.hpp"
#include "mfem.hpp"
#include <cmath>

using namespace mfem;

namespace amr_diagnostic_tests
{

TEST_CASE("ThresholdRefiner Marked Elements", "[AMR]")
{
   const int dim = 2;
   const int order = 1;

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   mesh.EnsureNCMesh();

   H1_FECollection fec(order, dim);
   FiniteElementSpace fespace(&mesh, &fec);

   GridFunction x(&fespace);
   x = 0.0;

   ConstantCoefficient one(1.0);
   DiffusionIntegrator *integ = new DiffusionIntegrator(one);

   auto flux_fes = new FiniteElementSpace(&mesh, &fec, dim);
   ZienkiewiczZhuEstimator estimator(*integ, x, flux_fes);
   estimator.SetAnisotropic();

   ThresholdRefiner refiner(estimator);
   refiner.SetTotalErrorFraction(0.7);

   SECTION("Marked elements can be read after Apply")
   {
      Array<int> ess_bdr(mesh.bdr_attributes.Max());
      ess_bdr = 1;

      BilinearForm a(&fespace);
      a.AddDomainIntegrator(integ);

      LinearForm b(&fespace);
      b.AddDomainIntegrator(new DomainLFIntegrator(one));

      ConstantCoefficient zero(0.0);
      x.ProjectBdrCoefficient(zero, ess_bdr);

      Array<int> ess_tdof_list;
      fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

      b.Assemble();
      a.Assemble();

      OperatorPtr A;
      Vector B, X;
      const int copy_interior = 1;
      a.FormLinearSystem(ess_tdof_list, x, b, A, X, B, copy_interior);

      GSSmoother M((SparseMatrix&)(*A));
      PCG(*A, M, B, X, 0, 200, 1e-12, 0.0);

      a.RecoverFEMSolution(X, b, x);

      long mesh_seq_before = mesh.GetSequence();
      refiner.Apply(mesh);
      long mesh_seq_after = mesh.GetSequence();

      long long num_marked = refiner.GetNumMarkedElements();
      real_t threshold = refiner.GetThreshold();

      REQUIRE(num_marked >= 0);
      REQUIRE(threshold >= 0.0);
      REQUIRE(mesh_seq_after >= mesh_seq_before);

      if (refiner.Refined())
      {
         REQUIRE(num_marked > 0);
         REQUIRE(mesh_seq_after > mesh_seq_before);
      }
   }

   SECTION("GetMarkedElements returns consistent information")
   {
      Array<int> ess_bdr(mesh.bdr_attributes.Max());
      ess_bdr = 1;

      BilinearForm a(&fespace);
      a.AddDomainIntegrator(integ);

      LinearForm b(&fespace);
      b.AddDomainIntegrator(new DomainLFIntegrator(one));

      ConstantCoefficient zero(0.0);
      x.ProjectBdrCoefficient(zero, ess_bdr);

      Array<int> ess_tdof_list;
      fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

      b.Assemble();
      a.Assemble();

      OperatorPtr A;
      Vector B, X;
      const int copy_interior = 1;
      a.FormLinearSystem(ess_tdof_list, x, b, A, X, B, copy_interior);

      GSSmoother M((SparseMatrix&)(*A));
      PCG(*A, M, B, X, 0, 200, 1e-12, 0.0);

      a.RecoverFEMSolution(X, b, x);

      const Array<Refinement> &marked_before = refiner.GetMarkedElements();
      REQUIRE(marked_before.Size() == 0);

      refiner.Apply(mesh);

      const Array<Refinement> &marked_after = refiner.GetMarkedElements();
      long long num_marked = refiner.GetNumMarkedElements();

      REQUIRE(marked_after.Size() == (int)num_marked);

      for (int i = 0; i < marked_after.Size(); i++)
      {
         REQUIRE(marked_after[i].index >= 0);
         REQUIRE(marked_after[i].index < mesh.GetNE());
      }
   }

   SECTION("GetEstimator returns the associated estimator")
   {
      const ErrorEstimator &est_const = refiner.GetEstimator();
      REQUIRE(&est_const == &estimator);

      ErrorEstimator &est_nonconst = refiner.GetEstimator();
      REQUIRE(&est_nonconst == &estimator);
   }
}

TEST_CASE("Error Estimator Mesh Sequence", "[AMR]")
{
   const int dim = 2;
   const int order = 1;

   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL);
   mesh.EnsureNCMesh();

   H1_FECollection fec(order, dim);
   FiniteElementSpace fespace(&mesh, &fec);

   GridFunction x(&fespace);
   x = 0.0;

   ConstantCoefficient one(1.0);
   DiffusionIntegrator *integ = new DiffusionIntegrator(one);

   SECTION("ZienkiewiczZhuEstimator tracks mesh sequence")
   {
      auto flux_fes = new FiniteElementSpace(&mesh, &fec, dim);
      ZienkiewiczZhuEstimator estimator(*integ, x, flux_fes);
      estimator.SetAnisotropic();

      long mesh_seq_initial = mesh.GetSequence();

      Array<int> ess_bdr(mesh.bdr_attributes.Max());
      ess_bdr = 1;

      BilinearForm a(&fespace);
      a.AddDomainIntegrator(integ);

      LinearForm b(&fespace);
      b.AddDomainIntegrator(new DomainLFIntegrator(one));

      ConstantCoefficient zero(0.0);
      x.ProjectBdrCoefficient(zero, ess_bdr);

      Array<int> ess_tdof_list;
      fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

      b.Assemble();
      a.Assemble();

      OperatorPtr A;
      Vector B, X;
      const int copy_interior = 1;
      a.FormLinearSystem(ess_tdof_list, x, b, A, X, B, copy_interior);

      GSSmoother M((SparseMatrix&)(*A));
      PCG(*A, M, B, X, 0, 200, 1e-12, 0.0);

      a.RecoverFEMSolution(X, b, x);

      const Vector &local_errors_before = estimator.GetLocalErrors();
      real_t total_error_before = estimator.GetTotalError();

      REQUIRE(local_errors_before.Size() == mesh.GetNE());
      REQUIRE(total_error_before >= 0.0);

      long est_seq = estimator.GetCurrentSequence();
      REQUIRE(est_seq == mesh.GetSequence());
      REQUIRE(estimator.IsMeshModified() == false);

      ThresholdRefiner refiner(estimator);
      refiner.SetTotalErrorFraction(0.7);
      refiner.Apply(mesh);

      long mesh_seq_after_refine = mesh.GetSequence();
      REQUIRE(mesh_seq_after_refine > mesh_seq_initial);
      REQUIRE(estimator.IsMeshModified() == true);

      fespace.Update();
      x.Update();
      a.Update();
      b.Update();

      const Vector &local_errors_after = estimator.GetLocalErrors();
      real_t total_error_after = estimator.GetTotalError();

      REQUIRE(local_errors_after.Size() == mesh.GetNE());
      REQUIRE(total_error_after >= 0.0);
      REQUIRE(estimator.IsMeshModified() == false);
      REQUIRE(estimator.GetCurrentSequence() == mesh.GetSequence());
   }

   SECTION("Reset estimator clears stale state")
   {
      auto flux_fes = new FiniteElementSpace(&mesh, &fec, dim);
      ZienkiewiczZhuEstimator estimator(*integ, x, flux_fes);
      estimator.SetAnisotropic();

      Array<int> ess_bdr(mesh.bdr_attributes.Max());
      ess_bdr = 1;

      BilinearForm a(&fespace);
      a.AddDomainIntegrator(integ);

      LinearForm b(&fespace);
      b.AddDomainIntegrator(new DomainLFIntegrator(one));

      ConstantCoefficient zero(0.0);
      x.ProjectBdrCoefficient(zero, ess_bdr);

      Array<int> ess_tdof_list;
      fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

      b.Assemble();
      a.Assemble();

      OperatorPtr A;
      Vector B, X;
      const int copy_interior = 1;
      a.FormLinearSystem(ess_tdof_list, x, b, A, X, B, copy_interior);

      GSSmoother M((SparseMatrix&)(*A));
      PCG(*A, M, B, X, 0, 200, 1e-12, 0.0);

      a.RecoverFEMSolution(X, b, x);

      const Vector &local_errors_1 = estimator.GetLocalErrors();
      REQUIRE(local_errors_1.Size() > 0);
      long seq1 = estimator.GetCurrentSequence();
      REQUIRE(seq1 >= 0);

      estimator.Reset();
      REQUIRE(estimator.GetCurrentSequence() == -1);

      const Vector &local_errors_2 = estimator.GetLocalErrors();
      REQUIRE(local_errors_2.Size() == local_errors_1.Size());
      long seq2 = estimator.GetCurrentSequence();
      REQUIRE(seq2 == seq1);
   }
}

TEST_CASE("PCG/CG Stats Version Consistency", "[AMR][Solver]")
{
   const int size = 50;

   SparseMatrix A(size);
   for (int i = 0; i < size; i++)
   {
      A.Set(i, i, 2.0);
      if (i > 0) { A.Set(i, i-1, -1.0); }
      if (i < size-1) { A.Set(i, i+1, -1.0); }
   }
   A.Finalize();

   Vector b(size);
   b = 1.0;

   SECTION("CG stats version returns correct statistics")
   {
      Vector x1(size);
      x1 = 0.0;
      CG(A, b, x1, 0, 1000, 1e-24, 0.0);

      Vector x2(size);
      x2 = 0.0;
      IterativeSolverStats stats;
      CG(A, b, x2, &stats, 0, 1000, 1e-24, 0.0);

      for (int i = 0; i < size; i++)
      {
         REQUIRE(x1(i) == MFEM_Approx(x2(i)));
      }

      REQUIRE(stats.num_iterations > 0);
      REQUIRE(stats.converged == true);
      REQUIRE(stats.initial_norm > 0.0);
      REQUIRE(stats.final_norm >= 0.0);
      REQUIRE(stats.GetFinalRelNorm() >= 0.0);
      REQUIRE(stats.GetFinalRelNorm() <= 1.0);
   }

   SECTION("PCG stats version returns correct statistics")
   {
      GSSmoother M(A);

      Vector x1(size);
      x1 = 0.0;
      PCG(A, M, b, x1, 0, 1000, 1e-24, 0.0);

      Vector x2(size);
      x2 = 0.0;
      IterativeSolverStats stats;
      PCG(A, M, b, x2, &stats, 0, 1000, 1e-24, 0.0);

      for (int i = 0; i < size; i++)
      {
         REQUIRE(x1(i) == MFEM_Approx(x2(i)));
      }

      REQUIRE(stats.num_iterations > 0);
      REQUIRE(stats.converged == true);
      REQUIRE(stats.initial_norm > 0.0);
      REQUIRE(stats.final_norm >= 0.0);
   }

   SECTION("IterativeSolverStats default values are correct")
   {
      IterativeSolverStats stats;

      REQUIRE(stats.num_iterations == -1);
      REQUIRE(stats.converged == false);
      REQUIRE(stats.initial_norm == -1.0);
      REQUIRE(stats.final_norm == -1.0);
   }

   SECTION("IterativeSolverStats Reset works correctly")
   {
      IterativeSolverStats stats;
      stats.num_iterations = 5;
      stats.converged = true;
      stats.initial_norm = 1.0;
      stats.final_norm = 1e-6;

      stats.Reset();

      REQUIRE(stats.num_iterations == -1);
      REQUIRE(stats.converged == false);
      REQUIRE(stats.initial_norm == -1.0);
      REQUIRE(stats.final_norm == -1.0);
   }

   SECTION("PCG with NULL stats behaves like standard PCG")
   {
      GSSmoother M(A);

      Vector x1(size);
      x1 = 0.0;
      PCG(A, M, b, x1, 0, 1000, 1e-24, 0.0);

      Vector x2(size);
      x2 = 0.0;
      PCG(A, M, b, x2, NULL, 0, 1000, 1e-24, 0.0);

      for (int i = 0; i < size; i++)
      {
         REQUIRE(x1(i) == MFEM_Approx(x2(i)));
      }
   }

   SECTION("CGSolver stats match PCG function stats")
   {
      GSSmoother M(A);

      Vector x1(size);
      x1 = 0.0;
      IterativeSolverStats stats_pcg;
      PCG(A, M, b, x1, &stats_pcg, 0, 1000, 1e-24, 0.0);

      Vector x2(size);
      x2 = 0.0;
      CGSolver cg;
      cg.SetRelTol(1e-12);
      cg.SetAbsTol(0.0);
      cg.SetMaxIter(1000);
      cg.SetOperator(A);
      cg.SetPreconditioner(M);
      cg.Mult(b, x2);

      for (int i = 0; i < size; i++)
      {
         REQUIRE(x1(i) == MFEM_Approx(x2(i)));
      }

      REQUIRE(stats_pcg.num_iterations == cg.GetNumIterations());
      REQUIRE(stats_pcg.converged == cg.GetConverged());
      REQUIRE(stats_pcg.initial_norm == MFEM_Approx(cg.GetInitialNorm()));
      REQUIRE(stats_pcg.final_norm == MFEM_Approx(cg.GetFinalNorm()));
   }
}

TEST_CASE("Full AMR Diagnostic Integration", "[AMR]")
{
   const int dim = 2;
   const int order = 1;
   const int max_dofs = 200;

   Mesh mesh = Mesh::MakeCartesian2D(3, 3, Element::QUADRILATERAL);
   mesh.EnsureNCMesh();

   H1_FECollection fec(order, dim);
   FiniteElementSpace fespace(&mesh, &fec);

   GridFunction x(&fespace);
   x = 0.0;

   ConstantCoefficient one(1.0);
   ConstantCoefficient zero(0.0);

   BilinearForm a(&fespace);
   BilinearFormIntegrator *integ = new DiffusionIntegrator(one);
   a.AddDomainIntegrator(integ);

   LinearForm b(&fespace);
   b.AddDomainIntegrator(new DomainLFIntegrator(one));

   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;

   auto flux_fes = new FiniteElementSpace(&mesh, &fec, dim);
   ZienkiewiczZhuEstimator estimator(*integ, x, flux_fes);
   estimator.SetAnisotropic();

   ThresholdRefiner refiner(estimator);
   refiner.SetTotalErrorFraction(0.7);

   int amr_iterations = 0;
   for (int it = 0; ; it++)
   {
      int cdofs = fespace.GetTrueVSize();
      amr_iterations++;

      long mesh_seq_before = mesh.GetSequence();

      Array<int> ess_tdof_list;
      x.ProjectBdrCoefficient(zero, ess_bdr);
      fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

      b.Assemble();
      a.Assemble();

      OperatorPtr A;
      Vector B, X;
      const int copy_interior = 1;
      a.FormLinearSystem(ess_tdof_list, x, b, A, X, B, copy_interior);

      GSSmoother M((SparseMatrix&)(*A));

      IterativeSolverStats stats;
      PCG(*A, M, B, X, &stats, 0, 200, 1e-12, 0.0);

      REQUIRE(stats.num_iterations > 0);
      REQUIRE(stats.converged == true);

      a.RecoverFEMSolution(X, b, x);

      const Vector &local_errors = estimator.GetLocalErrors();
      REQUIRE(local_errors.Size() == mesh.GetNE());

      long mesh_seq_before_refine = mesh.GetSequence();
      long est_seq_before = estimator.GetCurrentSequence();
      REQUIRE(est_seq_before == mesh_seq_before_refine);
      REQUIRE(estimator.IsMeshModified() == false);

      if (cdofs > max_dofs)
      {
         break;
      }

      refiner.Apply(mesh);
      long mesh_seq_after_refine = mesh.GetSequence();

      long long num_marked = refiner.GetNumMarkedElements();
      REQUIRE(num_marked >= 0);

      const Array<Refinement> &marked = refiner.GetMarkedElements();
      REQUIRE(marked.Size() == (int)num_marked);

      REQUIRE(estimator.IsMeshModified() == (refiner.Refined() ? true : false));

      if (refiner.Stop())
      {
         break;
      }

      if (refiner.Refined())
      {
         REQUIRE(mesh_seq_after_refine > mesh_seq_before_refine);
         REQUIRE(num_marked > 0);
      }

      fespace.Update();
      x.Update();
      a.Update();
      b.Update();

      long mesh_seq_after_update = mesh.GetSequence();
      REQUIRE(mesh_seq_after_update == mesh_seq_after_refine);

      if (amr_iterations > 10)
      {
         break;
      }
   }

   REQUIRE(amr_iterations > 0);
}

}
