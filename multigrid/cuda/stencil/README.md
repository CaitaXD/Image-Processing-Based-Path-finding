# CUDA multigrid stencil

Solves `A*x = b` with multigrid-preconditioned conjugate gradient. `A` is a
caller-defined, symmetric positive-definite 3×3 stencil, with coefficients
that may vary per cell. It must be suitable for the built-in damped Jacobi
smoother. This is not an arbitrary CUDA-kernel or nonsymmetric solver.

1. Allocate `MG_Level_CPU` with `mg_level_cpu_ensure`. Fill the nine coefficient
   planes in row-major offset order, `inv_diag` with the reciprocal center
   coefficient, and `active` with `1` for unknowns and `0` for uncoupled cells.
2. Call `solver_init(&solver, &fine)`. It builds and uploads the hierarchy;
   the caller can then release `fine` with `mg_level_cpu_destroy`.
3. Allocate reusable execution state with `workspace_init(&work, &solver)`.
   Call `solve(&solver, &work, b, x, max_iter, tol)` with two distinct
   single-channel `f32` GPU matrices. `b` is read-only; `x` holds the initial
   guess and receives the answer in place.

The solver owns only the hierarchy. Separate workspaces can share it without
sharing mutable iteration state. Neither the solver nor the workspace owns
`b` or `x`, and a solve does not allocate or copy either vector.

To embed the solve in a CUDA graph, capture `prepare` in the prefix and
attach it to the graph returned by `capture_iterations`; both must use
the same solution buffer, workspace, and tolerance. Keep all captured
buffers alive until the graph is done and destroyed, then call
`workspace_destroy` and `solver_destroy`.
