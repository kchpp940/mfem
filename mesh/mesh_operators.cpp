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

#include "mesh_operators.hpp"
#include "pmesh.hpp"
#include "../fem/fespace.hpp"
#include "../fem/estimators.hpp"
#include "../linalg/solvers.hpp"
#include "../linalg/vector.hpp"
#include "../general/array.hpp"
#include <iomanip>
#include <sstream>
#include <limits>

namespace mfem
{

MeshOperatorSequence::~MeshOperatorSequence()
{
   // delete in reverse order
   for (int i = sequence.Size()-1; i >= 0; i--)
   {
      delete sequence[i];
   }
}

int MeshOperatorSequence::ApplyImpl(Mesh &mesh)
{
   if (sequence.Size() == 0) { return NONE; }
next_step:
   step = (step + 1) % sequence.Size();
   bool last = (step == sequence.Size() - 1);
   int mod = sequence[step]->ApplyImpl(mesh);
   switch (mod & MASK_ACTION)
   {
      case NONE:     if (last) { return NONE; } goto next_step;
      case CONTINUE: return last ? mod : (REPEAT | (mod & MASK_INFO));
      case STOP:     return STOP;
      case REPEAT:    --step; return mod;
   }
   return NONE;
}

void MeshOperatorSequence::Reset()
{
   for (int i = 0; i < sequence.Size(); i++)
   {
      sequence[i]->Reset();
   }
   step = 0;
}


ThresholdRefiner::ThresholdRefiner(ErrorEstimator &est)
   : estimator(est)
{
   aniso_estimator = dynamic_cast<AnisotropicErrorEstimator*>(&estimator);
   total_norm_p = infinity();
   total_err_goal = 0.0;
   total_fraction = 0.5;
   local_err_goal = 0.0;
   max_elements = std::numeric_limits<long long>::max();

   threshold = 0.0;
   num_marked_elements = 0LL;

   non_conforming = -1;
   nc_limit = 0;
}

real_t ThresholdRefiner::GetNorm(const Vector &local_err, Mesh &mesh) const
{
#ifdef MFEM_USE_MPI
   ParMesh *pmesh = dynamic_cast<ParMesh*>(&mesh);
   if (pmesh)
   {
      return ParNormlp(local_err, total_norm_p, pmesh->GetComm());
   }
#endif
   return local_err.Normlp(total_norm_p);
}

int ThresholdRefiner::MarkWithoutRefining(Mesh & mesh,
                                          Array<Refinement> & refinements)
{
   threshold = 0.0;
   num_marked_elements = 0LL;
   refinements.SetSize(0);

   const long long num_elements = mesh.GetGlobalNE();
   if (num_elements >= max_elements) { return STOP; }

   const int NE = mesh.GetNE();
   const Vector &local_err = estimator.GetLocalErrors();
   MFEM_ASSERT(local_err.Size() == NE, "invalid size of local_err");

   const real_t total_err = GetNorm(local_err, mesh);
   if (total_err <= total_err_goal) { return STOP; }

   if (total_norm_p < infinity())
   {
      threshold = std::max((real_t) (total_err * total_fraction *
                                     std::pow(num_elements, -1.0/total_norm_p)),
                           local_err_goal);
   }
   else
   {
      threshold = std::max(total_err * total_fraction, local_err_goal);
   }

   for (int el = 0; el < NE; el++)
   {
      if (local_err(el) > threshold)
      {
         refinements.Append(Refinement(el));
      }
   }

   if (aniso_estimator)
   {
      const Array<int> &aniso_flags = aniso_estimator->GetAnisotropicFlags();
      if (aniso_flags.Size() > 0)
      {
         for (int i = 0; i < refinements.Size(); i++)
         {
            Refinement &ref = refinements[i];
            ref.SetType(aniso_flags[ref.index]);
         }
      }
   }

   return NONE;
}

int ThresholdRefiner::ApplyImpl(Mesh &mesh)
{
   const int action = MarkWithoutRefining(mesh, marked_elements);
   if (action == STOP) { return STOP; }

   num_marked_elements = mesh.ReduceInt(marked_elements.Size());
   if (num_marked_elements == 0LL) { return STOP; }

   mesh.GeneralRefinement(marked_elements, non_conforming, nc_limit);
   return static_cast<int>(CONTINUE) + static_cast<int>(REFINED);
}

void ThresholdRefiner::Reset()
{
   estimator.Reset();
   num_marked_elements = 0LL;
   // marked_elements.SetSize(0); // not necessary
}


int ThresholdDerefiner::ApplyImpl(Mesh &mesh)
{
   if (mesh.Conforming()) { return NONE; }

   const Vector &local_err = estimator.GetLocalErrors();
   bool derefs = mesh.DerefineByError(local_err, threshold, nc_limit, op);

   return derefs ? static_cast<int>(CONTINUE) + static_cast<int>(DEREFINED) : NONE;
}


int CoefficientRefiner::ApplyImpl(Mesh &mesh)
{
   int max_it = 1;
   return PreprocessMesh(mesh, max_it);
}

int CoefficientRefiner::PreprocessMesh(Mesh &mesh, int max_it)
{
   int rank = 0;
   MFEM_VERIFY(max_it > 0, "max_it must be strictly positive")

   int dim = mesh.Dimension();
   L2_FECollection l2fec(order, dim);
   FiniteElementSpace* l2fes = NULL;

   bool par = false;
   GridFunction *gf = NULL;

#ifdef MFEM_USE_MPI
   ParMesh* pmesh = dynamic_cast<ParMesh*>(&mesh);
   if (pmesh && pmesh->Nonconforming())
   {
      par = true;
      l2fes = new ParFiniteElementSpace(pmesh, &l2fec);
      gf = new ParGridFunction(static_cast<ParFiniteElementSpace*>(l2fes));
   }
#endif
   if (!par)
   {
      l2fes = new FiniteElementSpace(&mesh, &l2fec);
      gf = new GridFunction(l2fes);
   }

   // If custom integration rule has not been set,
   // then use the default integration rule
   if (!irs)
   {
      int order_quad = 2*order + 3;
      for (int i=0; i < Geometry::NumGeom; ++i)
      {
         ir_default[i] = &(IntRules.Get(i, order_quad));
      }
      irs = ir_default;
   }

   for (int i = 0; i < max_it; i++)
   {
      // Compute number of elements and L2-norm of f.
      int NE = mesh.GetNE();
      int globalNE = 0;
      real_t norm_of_coeff = 0.0;
      if (par)
      {
#ifdef MFEM_USE_MPI
         globalNE = pmesh->GetGlobalNE();
         norm_of_coeff = ComputeGlobalLpNorm(2.0,*coeff,*pmesh,irs);
#endif
      }
      else
      {
         globalNE = NE;
         norm_of_coeff = ComputeLpNorm(2.0,*coeff,mesh,irs);
      }

      // Compute average L2-norm of f
      real_t av_norm_of_coeff = norm_of_coeff / sqrt(globalNE);

      // Compute element-wise L2-norms of (I - Π) f
      Vector element_norms_of_fine_scale(NE);
      gf->SetSpace(l2fes);
      gf->ProjectCoefficient(*coeff);
      gf->ComputeElementL2Errors(*coeff,element_norms_of_fine_scale,irs);

      // Define osc_K(f) := || h ⋅ (I - Π) f ||_K and select elements
      // for refinement based on threshold. Also record relative osc(f).
      global_osc = 0.0;
      mesh_refinements.SetSize(0);
      element_oscs.Destroy();
      element_oscs.SetSize(NE);
      element_oscs = 0.0;
      for (int j = 0; j < NE; j++)
      {
         real_t h = mesh.GetElementSize(j);
         real_t element_osc = h * element_norms_of_fine_scale(j);
         if ( element_osc > threshold * av_norm_of_coeff )
         {
            mesh_refinements.Append(j);
         }
         element_oscs(j) = element_osc/(norm_of_coeff + 1e-10);
         global_osc += element_osc*element_osc;
      }
#ifdef MFEM_USE_MPI
      if (par)
      {
         MPI_Comm comm = pmesh->GetComm();
         MPI_Allreduce(MPI_IN_PLACE, &global_osc, 1, MPITypeMap<real_t>::mpi_type,
                       MPI_SUM, comm);
         MPI_Comm_rank(comm, &rank);
      }
#endif
      global_osc = sqrt(global_osc)/(norm_of_coeff + 1e-10);

      // Exit if the global threshold or maximum number of elements is reached.
      if (global_osc < threshold || globalNE > max_elements)
      {
         if (global_osc > threshold && globalNE > max_elements && rank == 0 &&
             print_level)
         {
            MFEM_WARNING("Reached maximum number of elements "
                         "before resolving data to tolerance.");
         }
         delete l2fes;
         delete gf;
         return STOP;
      }

      // Refine elements.
      mesh.GeneralRefinement(mesh_refinements, nonconforming, nc_limit);
      l2fes->Update(false);
      gf->Update();

   }
   delete l2fes;
   delete gf;
   return static_cast<int>(CONTINUE) + static_cast<int>(REFINED);

}

void CoefficientRefiner::Reset()
{
   element_oscs.Destroy();
   global_osc = 0.0;
   coeff = NULL;
   irs = NULL;
}


int Rebalancer::ApplyImpl(Mesh &mesh)
{
#ifdef MFEM_USE_MPI
   ParMesh *pmesh = dynamic_cast<ParMesh*>(&mesh);
   if (pmesh && pmesh->Nonconforming())
   {
      pmesh->Rebalance();
      return static_cast<int>(CONTINUE) + static_cast<int>(REBALANCED);
   }
#endif
   return NONE;
}


void AMRQualityDiagnostic::ComputeElementQualityMetrics(Mesh &mesh,
                                                         MeshQualityMetrics &metrics)
{
   const int NE = mesh.GetNE();
   const int dim = mesh.Dimension();
   const int sdim = mesh.SpaceDimension();

   if (NE == 0)
   {
      return;
   }

   metrics.num_elements = mesh.GetGlobalNE();
   metrics.num_bdr_elements = mesh.GetNBE();
   metrics.poor_quality_threshold = config.poor_quality_aspect_ratio_threshold;

   real_t total_volume = 0.0;
   real_t total_aspect_ratio = 0.0;
   real_t total_skewness = 0.0;

   metrics.min_volume = std::numeric_limits<real_t>::max();
   metrics.max_volume = -std::numeric_limits<real_t>::max();
   metrics.min_aspect_ratio = std::numeric_limits<real_t>::max();
   metrics.max_aspect_ratio = -std::numeric_limits<real_t>::max();
   metrics.min_skewness = std::numeric_limits<real_t>::max();
   metrics.max_skewness = -std::numeric_limits<real_t>::max();
   metrics.num_poor_quality_elements = 0;

   if (dim != sdim)
   {
      metrics.min_volume = 1.0;
      metrics.max_volume = 1.0;
      metrics.mean_volume = 1.0;
      metrics.min_aspect_ratio = 1.0;
      metrics.max_aspect_ratio = 1.0;
      metrics.mean_aspect_ratio = 1.0;
      metrics.min_skewness = 0.0;
      metrics.max_skewness = 0.0;
      metrics.mean_skewness = 0.0;
      return;
   }

   DenseMatrix jacobian(dim);
   Vector aspr, skew, ori;

   for (int e = 0; e < NE; e++)
   {
      real_t volume = 0.0;
      mesh.GetElementJacobian(e, jacobian);
      mesh.GetGeometricParametersFromJacobian(jacobian, volume, aspr, skew, ori);

      volume = std::abs(volume);
      total_volume += volume;

      if (volume < metrics.min_volume) { metrics.min_volume = volume; }
      if (volume > metrics.max_volume) { metrics.max_volume = volume; }

      real_t max_aspr_e = 1.0;
      for (int i = 0; i < aspr.Size(); i++)
      {
         real_t a = aspr(i);
         if (a < 1.0 && a > 0.0) { a = 1.0 / a; }
         if (a > max_aspr_e) { max_aspr_e = a; }
      }

      total_aspect_ratio += max_aspr_e;
      if (max_aspr_e < metrics.min_aspect_ratio) { metrics.min_aspect_ratio = max_aspr_e; }
      if (max_aspr_e > metrics.max_aspect_ratio) { metrics.max_aspect_ratio = max_aspr_e; }

      if (max_aspr_e > config.poor_quality_aspect_ratio_threshold)
      {
         metrics.num_poor_quality_elements++;
      }

      real_t max_skew_e = 0.0;
      for (int i = 0; i < skew.Size(); i++)
      {
         real_t s = std::abs(skew(i));
         if (s > max_skew_e) { max_skew_e = s; }
      }

      total_skewness += max_skew_e;
      if (max_skew_e < metrics.min_skewness) { metrics.min_skewness = max_skew_e; }
      if (max_skew_e > metrics.max_skewness) { metrics.max_skewness = max_skew_e; }
   }

   if (NE > 0)
   {
      metrics.mean_volume = total_volume / NE;
      metrics.mean_aspect_ratio = total_aspect_ratio / NE;
      metrics.mean_skewness = total_skewness / NE;
   }
}


void AMRQualityDiagnostic::ComputeErrorMetrics(ErrorEstimator *estimator,
                                                MeshQualityMetrics &metrics)
{
   if (!estimator)
   {
      return;
   }

   const Vector &local_errors = estimator->GetLocalErrors();
   const int NE = local_errors.Size();

   if (NE == 0)
   {
      return;
   }

   metrics.total_error = estimator->GetTotalError();

   real_t total_local_error = 0.0;
   metrics.min_local_error = std::numeric_limits<real_t>::max();
   metrics.max_local_error = -std::numeric_limits<real_t>::max();

   for (int i = 0; i < NE; i++)
   {
      real_t err = local_errors(i);
      total_local_error += err;
      if (err < metrics.min_local_error) { metrics.min_local_error = err; }
      if (err > metrics.max_local_error) { metrics.max_local_error = err; }
   }

   metrics.mean_local_error = total_local_error / NE;
}


void AMRQualityDiagnostic::ComputeBoundaryRefinementMetrics(
   Mesh &mesh,
   const Array<Refinement> *marked_elements,
   MeshQualityMetrics &metrics)
{
   const int NBE = mesh.GetNBE();

   if (!marked_elements || marked_elements->Size() == 0 || NBE == 0)
   {
      metrics.num_bdr_refined_elements = 0;
      metrics.bdr_refinement_ratio = 0.0;
      return;
   }

   Array<int> bdr_adjacent_elements;
   for (int be = 0; be < NBE; be++)
   {
      int el, info;
      mesh.GetBdrElementAdjacentElement(be, el, info);
      if (el >= 0)
      {
         bdr_adjacent_elements.Append(el);
      }
   }

   bdr_adjacent_elements.Sort();
   bdr_adjacent_elements.Unique();

   long long num_bdr_adjacent = bdr_adjacent_elements.Size();
   long long num_bdr_refined = 0;

   for (int i = 0; i < marked_elements->Size(); i++)
   {
      int el_idx = (*marked_elements)[i].index;
      int left = 0, right = bdr_adjacent_elements.Size() - 1;
      while (left <= right)
      {
         int mid = (left + right) / 2;
         if (bdr_adjacent_elements[mid] == el_idx)
         {
            num_bdr_refined++;
            break;
         }
         else if (bdr_adjacent_elements[mid] < el_idx)
         {
            left = mid + 1;
         }
         else
         {
            right = mid - 1;
         }
      }
   }

   metrics.num_bdr_refined_elements = num_bdr_refined;
   if (num_bdr_adjacent > 0)
   {
      metrics.bdr_refinement_ratio = static_cast<real_t>(num_bdr_refined) / num_bdr_adjacent;
   }
   else
   {
      metrics.bdr_refinement_ratio = 0.0;
   }
}


void AMRQualityDiagnostic::ComputeDOFMetrics(FiniteElementSpace *fespace,
                                              MeshQualityMetrics &metrics)
{
   if (!fespace)
   {
      return;
   }

   metrics.ndofs = fespace->GetVSize();
   metrics.true_ndofs = fespace->GetTrueVSize();
}


void AMRQualityDiagnostic::RecordBeforeAMR(Mesh &mesh,
                                            FiniteElementSpace *fespace,
                                            ErrorEstimator *estimator)
{
   result.Reset();
   result.strict_mode = config.strict_mode;

   ComputeElementQualityMetrics(mesh, result.before);
   ComputeDOFMetrics(fespace, result.before);
   if (estimator)
   {
      ComputeErrorMetrics(estimator, result.before);
   }

   has_before_metrics = true;
   has_after_metrics = false;
}


void AMRQualityDiagnostic::RecordAfterAMR(Mesh &mesh,
                                           FiniteElementSpace *fespace,
                                           ErrorEstimator *estimator,
                                           const Array<Refinement> *marked_elements)
{
   if (!has_before_metrics)
   {
      return;
   }

   ComputeElementQualityMetrics(mesh, result.after);
   ComputeDOFMetrics(fespace, result.after);
   ComputeBoundaryRefinementMetrics(mesh, marked_elements, result.after);
   if (estimator)
   {
      ComputeErrorMetrics(estimator, result.after);
   }

   if (result.before.true_ndofs > 0)
   {
      result.dof_growth_factor = static_cast<real_t>(result.after.true_ndofs) /
                                  result.before.true_ndofs;
   }

   result.aspect_ratio_degradation = result.after.max_aspect_ratio -
                                      result.before.max_aspect_ratio;

   result.iteration_change = result.after.solver_iterations -
                              result.before.solver_iterations;

   has_after_metrics = true;
}


void AMRQualityDiagnostic::RecordSolverBeforeSolve(int iterations,
                                                    real_t residual,
                                                    bool converged)
{
   result.before.solver_iterations = iterations;
   result.before.solver_final_residual = residual;
   result.before.solver_converged = converged;
}


void AMRQualityDiagnostic::RecordSolverAfterSolve(int iterations,
                                                   real_t residual,
                                                   bool converged)
{
   result.after.solver_iterations = iterations;
   result.after.solver_final_residual = residual;
   result.after.solver_converged = converged;

   result.iteration_change = result.after.solver_iterations -
                              result.before.solver_iterations;
}


void AMRQualityDiagnostic::RecordSolverConvergence(const IterativeSolver &solver,
                                                    bool is_after_solve)
{
   int iterations = solver.GetNumIterations();
   bool converged = solver.GetConverged();

   if (is_after_solve)
   {
      RecordSolverAfterSolve(iterations, 0.0, converged);
   }
   else
   {
      RecordSolverBeforeSolve(iterations, 0.0, converged);
   }
}


bool AMRQualityDiagnostic::CheckAspectRatioThreshold() const
{
   return (result.after.max_aspect_ratio <= config.max_allowed_aspect_ratio);
}


bool AMRQualityDiagnostic::CheckPoorQualityElements() const
{
   if (result.after.num_elements == 0)
   {
      return true;
   }

   real_t poor_fraction = static_cast<real_t>(result.after.num_poor_quality_elements) /
                           result.after.num_elements;

   return (poor_fraction <= config.max_poor_quality_fraction);
}


bool AMRQualityDiagnostic::CheckDOFGrowth() const
{
   return (result.dof_growth_factor <= config.max_dof_growth_per_step);
}


bool AMRQualityDiagnostic::CheckIterationIncrease() const
{
   if (result.before.solver_iterations <= 0)
   {
      return true;
   }

   return (result.iteration_change <= config.max_iteration_increase);
}


bool AMRQualityDiagnostic::CheckStrictMode()
{
   if (!config.strict_mode)
   {
      result.passed = true;
      return true;
   }

   if (!has_before_metrics || !has_after_metrics)
   {
      result.passed = true;
      return true;
   }

   result.passed = true;
   result.failure_reason.clear();

   if (!CheckAspectRatioThreshold())
   {
      result.passed = false;
      std::ostringstream oss;
      oss << "Maximum aspect ratio exceeded: " << result.after.max_aspect_ratio
          << " > " << config.max_allowed_aspect_ratio;
      if (!result.failure_reason.empty()) { result.failure_reason += "; "; }
      result.failure_reason += oss.str();
   }

   if (!CheckPoorQualityElements())
   {
      result.passed = false;
      real_t poor_fraction = 0.0;
      if (result.after.num_elements > 0)
      {
         poor_fraction = static_cast<real_t>(result.after.num_poor_quality_elements) /
                         result.after.num_elements;
      }
      std::ostringstream oss;
      oss << "Poor quality element fraction exceeded: " << poor_fraction
          << " > " << config.max_poor_quality_fraction
          << " (" << result.after.num_poor_quality_elements
          << " of " << result.after.num_elements << " elements)";
      if (!result.failure_reason.empty()) { result.failure_reason += "; "; }
      result.failure_reason += oss.str();
   }

   if (!CheckDOFGrowth())
   {
      result.passed = false;
      std::ostringstream oss;
      oss << "DOF growth factor exceeded: " << result.dof_growth_factor
          << " > " << config.max_dof_growth_per_step
          << " (from " << result.before.true_ndofs
          << " to " << result.after.true_ndofs << ")";
      if (!result.failure_reason.empty()) { result.failure_reason += "; "; }
      result.failure_reason += oss.str();
   }

   if (!CheckIterationIncrease())
   {
      result.passed = false;
      std::ostringstream oss;
      oss << "Solver iteration increase exceeded: " << result.iteration_change
          << " > " << config.max_iteration_increase
          << " (from " << result.before.solver_iterations
          << " to " << result.after.solver_iterations << ")";
      if (!result.failure_reason.empty()) { result.failure_reason += "; "; }
      result.failure_reason += oss.str();
   }

   return result.passed;
}


void AMRQualityDiagnostic::PrintShortReport(std::ostream &out) const
{
   if (!has_before_metrics)
   {
      return;
   }

   out << "\n";
   out << "========================================================================\n";
   out << "           AMR Quality Diagnostic Summary\n";
   out << "========================================================================\n";

   if (has_after_metrics)
   {
      out << "  Elements: " << result.before.num_elements
          << " -> " << result.after.num_elements
          << " (" << std::fixed << std::setprecision(1)
          << (100.0 * (result.after.num_elements - result.before.num_elements) /
              result.before.num_elements)
          << "% increase)\n";

      out << "  DOFs: " << result.before.true_ndofs
          << " -> " << result.after.true_ndofs
          << " (growth factor: " << std::fixed << std::setprecision(2)
          << result.dof_growth_factor << ")\n";

      out << "  Max Aspect Ratio: " << std::fixed << std::setprecision(2)
          << result.before.max_aspect_ratio
          << " -> " << result.after.max_aspect_ratio << "\n";

      out << "  Poor Quality Elements: " << result.before.num_poor_quality_elements
          << " -> " << result.after.num_poor_quality_elements << "\n";

      if (result.after.solver_iterations > 0)
      {
         out << "  Solver Iterations: " << result.before.solver_iterations
             << " -> " << result.after.solver_iterations << "\n";
      }

      if (config.strict_mode)
      {
         out << "  Strict Mode Check: "
             << (result.passed ? "PASSED" : "FAILED") << "\n";
         if (!result.passed)
         {
            out << "  Failure Reason: " << result.failure_reason << "\n";
         }
      }
   }
   else
   {
      out << "  Elements: " << result.before.num_elements << "\n";
      out << "  DOFs: " << result.before.true_ndofs << "\n";
      out << "  Max Aspect Ratio: " << std::fixed << std::setprecision(2)
          << result.before.max_aspect_ratio << "\n";
      out << "  Poor Quality Elements: " << result.before.num_poor_quality_elements
          << "\n";
   }

   out << "========================================================================\n";
   out << "\n";
}


void AMRQualityDiagnostic::PrintReport(std::ostream &out) const
{
   if (config.print_level >= 1)
   {
      PrintShortReport(out);
   }

   if (config.print_level < 2)
   {
      return;
   }

   out << "\n";
   out << "========================================================================\n";
   out << "           Detailed AMR Quality Diagnostic Report\n";
   out << "========================================================================\n";

   out << "\n--- Before AMR ---\n";
   out << "  Element Count: " << result.before.num_elements << "\n";
   out << "  Boundary Element Count: " << result.before.num_bdr_elements << "\n";
   out << "\n";
   out << "  Volume Statistics:\n";
   out << "    Min: " << std::scientific << std::setprecision(4)
       << result.before.min_volume << "\n";
   out << "    Max: " << std::scientific << std::setprecision(4)
       << result.before.max_volume << "\n";
   out << "    Mean: " << std::scientific << std::setprecision(4)
       << result.before.mean_volume << "\n";
   out << "\n";
   out << "  Aspect Ratio Statistics:\n";
   out << "    Min: " << std::fixed << std::setprecision(2)
       << result.before.min_aspect_ratio << "\n";
   out << "    Max: " << std::fixed << std::setprecision(2)
       << result.before.max_aspect_ratio << "\n";
   out << "    Mean: " << std::fixed << std::setprecision(2)
       << result.before.mean_aspect_ratio << "\n";
   out << "\n";
   out << "  Skewness Statistics (radians):\n";
   out << "    Min: " << std::fixed << std::setprecision(4)
       << result.before.min_skewness << "\n";
   out << "    Max: " << std::fixed << std::setprecision(4)
       << result.before.max_skewness << "\n";
   out << "    Mean: " << std::fixed << std::setprecision(4)
       << result.before.mean_skewness << "\n";
   out << "\n";
   out << "  Poor Quality Elements (AR > "
       << config.poor_quality_aspect_ratio_threshold << "): "
       << result.before.num_poor_quality_elements << "\n";
   out << "\n";
   out << "  DOF Statistics:\n";
   out << "    Total DOFs: " << result.before.ndofs << "\n";
   out << "    True DOFs: " << result.before.true_ndofs << "\n";
   out << "\n";
   if (result.before.total_error > 0.0 || result.before.max_local_error > 0.0)
   {
      out << "  Error Statistics:\n";
      out << "    Total Error: " << std::scientific << std::setprecision(4)
          << result.before.total_error << "\n";
      out << "    Min Local Error: " << std::scientific << std::setprecision(4)
          << result.before.min_local_error << "\n";
      out << "    Max Local Error: " << std::scientific << std::setprecision(4)
          << result.before.max_local_error << "\n";
      out << "    Mean Local Error: " << std::scientific << std::setprecision(4)
          << result.before.mean_local_error << "\n";
   }
   out << "\n";
   if (result.before.solver_iterations > 0)
   {
      out << "  Solver Statistics:\n";
      out << "    Iterations: " << result.before.solver_iterations << "\n";
      out << "    Converged: " << (result.before.solver_converged ? "Yes" : "No") << "\n";
   }

   if (has_after_metrics)
   {
      out << "\n--- After AMR ---\n";
      out << "  Element Count: " << result.after.num_elements << "\n";
      out << "  Boundary Element Count: " << result.after.num_bdr_elements << "\n";
      out << "\n";
      out << "  Volume Statistics:\n";
      out << "    Min: " << std::scientific << std::setprecision(4)
          << result.after.min_volume << "\n";
      out << "    Max: " << std::scientific << std::setprecision(4)
          << result.after.max_volume << "\n";
      out << "    Mean: " << std::scientific << std::setprecision(4)
          << result.after.mean_volume << "\n";
      out << "\n";
      out << "  Aspect Ratio Statistics:\n";
      out << "    Min: " << std::fixed << std::setprecision(2)
          << result.after.min_aspect_ratio << "\n";
      out << "    Max: " << std::fixed << std::setprecision(2)
          << result.after.max_aspect_ratio << "\n";
      out << "    Mean: " << std::fixed << std::setprecision(2)
          << result.after.mean_aspect_ratio << "\n";
      out << "\n";
      out << "  Skewness Statistics (radians):\n";
      out << "    Min: " << std::fixed << std::setprecision(4)
          << result.after.min_skewness << "\n";
      out << "    Max: " << std::fixed << std::setprecision(4)
          << result.after.max_skewness << "\n";
      out << "    Mean: " << std::fixed << std::setprecision(4)
          << result.after.mean_skewness << "\n";
      out << "\n";
      out << "  Poor Quality Elements (AR > "
          << config.poor_quality_aspect_ratio_threshold << "): "
          << result.after.num_poor_quality_elements << "\n";
      out << "\n";
      out << "  Boundary Refinement Statistics:\n";
      out << "    Boundary-adjacent refined elements: "
          << result.after.num_bdr_refined_elements << "\n";
      out << "    Boundary refinement ratio: " << std::fixed << std::setprecision(2)
          << result.after.bdr_refinement_ratio << "\n";
      out << "\n";
      out << "  DOF Statistics:\n";
      out << "    Total DOFs: " << result.after.ndofs << "\n";
      out << "    True DOFs: " << result.after.true_ndofs << "\n";
      out << "    Growth Factor: " << std::fixed << std::setprecision(2)
          << result.dof_growth_factor << "\n";
      out << "\n";
      if (result.after.total_error > 0.0 || result.after.max_local_error > 0.0)
      {
         out << "  Error Statistics:\n";
         out << "    Total Error: " << std::scientific << std::setprecision(4)
             << result.after.total_error << "\n";
         out << "    Min Local Error: " << std::scientific << std::setprecision(4)
             << result.after.min_local_error << "\n";
         out << "    Max Local Error: " << std::scientific << std::setprecision(4)
             << result.after.max_local_error << "\n";
         out << "    Mean Local Error: " << std::scientific << std::setprecision(4)
             << result.after.mean_local_error << "\n";
      }
      out << "\n";
      if (result.after.solver_iterations > 0)
      {
         out << "  Solver Statistics:\n";
         out << "    Iterations: " << result.after.solver_iterations << "\n";
         out << "    Converged: " << (result.after.solver_converged ? "Yes" : "No") << "\n";
         out << "    Iteration Change: " << result.iteration_change << "\n";
      }

      out << "\n--- Changes ---\n";
      out << "  Element Count Change: "
          << (result.after.num_elements - result.before.num_elements) << "\n";
      out << "  DOF Growth Factor: " << std::fixed << std::setprecision(2)
          << result.dof_growth_factor << "\n";
      out << "  Max Aspect Ratio Change: " << std::fixed << std::setprecision(2)
          << result.aspect_ratio_degradation << "\n";
      out << "  Poor Quality Elements Change: "
          << (result.after.num_poor_quality_elements - result.before.num_poor_quality_elements)
          << "\n";

      if (config.strict_mode)
      {
         out << "\n--- Strict Mode Configuration ---\n";
         out << "  Max Allowed Aspect Ratio: " << config.max_allowed_aspect_ratio << "\n";
         out << "  Max Poor Quality Fraction: " << config.max_poor_quality_fraction << "\n";
         out << "  Max DOF Growth Per Step: " << config.max_dof_growth_per_step << "\n";
         out << "  Max Iteration Increase: " << config.max_iteration_increase << "\n";
         out << "\n";
         out << "  Strict Mode Check: "
             << (result.passed ? "PASSED" : "FAILED") << "\n";
         if (!result.passed)
         {
            out << "  Failure Reason: " << result.failure_reason << "\n";
         }
      }
   }

   out << "========================================================================\n";
   out << "\n";
}


void AMRQualityDiagnostic::Reset()
{
   result.Reset();
   has_before_metrics = false;
   has_after_metrics = false;
}


int AMRQualityDiagnosticWrapper::ApplyImpl(Mesh &mesh)
{
   diagnostic.RecordBeforeAMR(mesh, fespace, estimator);

   bool need_update = wrapped_operator.Apply(mesh);
   last_action = wrapped_operator.GetActionInfo();

   diagnostic.RecordAfterAMR(mesh, fespace, estimator, nullptr);

   if (diagnostic.GetConfig().print_level > 0)
   {
      diagnostic.PrintShortReport();
   }

   if (diagnostic.GetConfig().strict_mode)
   {
      diagnostic.CheckStrictMode();
      if (!diagnostic.GetLastResult().passed)
      {
         mfem::err << "\n*** AMR Quality Diagnostic Check FAILED ***\n";
         mfem::err << "Reason: " << diagnostic.GetFailureReason() << "\n\n";
         return STOP;
      }
   }

   return last_action;
}


void AMRQualityDiagnosticWrapper::Reset()
{
   wrapped_operator.Reset();
   diagnostic.Reset();
   last_action = NONE;
}


} // namespace mfem
