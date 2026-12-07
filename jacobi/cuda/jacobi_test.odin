package jacobi_cuda

import "core:testing"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import gpumg "procimg:multigrid/cuda"
import stencil "procimg:stencil/cuda"
import cpush "procimg:stencil"
import jacobi "procimg:jacobi/cuda"

@(test)
caller_owned_vectors_and_reusable_hierarchy :: proc(t: ^testing.T) {
    // Odd dimensions exercise coarsening, and these anisotropic, spatially
    // varying coefficients are independent of heat and its normalization.
    w :: 25
    h :: 19
    fine: cpush.Kernel
    cv.realloc(&fine.active, h, w)
    for k in 0..<9 { cv.realloc(&fine.coef[k], h, w) }
    rhs, got: cv.Mat(f32)
    cv.realloc(&rhs, h, w)
    cv.realloc(&got, h, w)
    defer cv.mat_destroy(&rhs)
    defer cv.mat_destroy(&got)

    want := proc(x, y: int) -> f32 {
        if x < 0 || y < 0 || x >= w || y >= h do return 0
        return f32((x + 3*y) % 11 - 5) * 0.25
    }
    for y in 0..<h {
        for x in 0..<w {
            i := x + y*w
            diag := 6 + f32(i % 5) * 0.25
            fine.coef[1].data[i] = -1
            fine.coef[3].data[i] = -0.5
            fine.coef[4].data[i] = diag
            fine.coef[5].data[i] = -0.5
            fine.coef[7].data[i] = -1
            fine.active.data[i] = 1
            rhs.data[i] = diag*want(x, y) - want(x, y-1) - want(x, y+1) -
                0.5*(want(x-1, y) + want(x+1, y))
        }
    }

    s: stencil.Stencil
    stencil.init(&s, &fine, w, h)
    for k in 0..<9 { if fine.coef[k].data != nil do cv.mat_destroy(&fine.coef[k]) }
    if fine.active.data != nil do cv.mat_destroy(&fine.active)
    defer stencil.destroy(&s)
    direct, captured: jacobi.Jacobi
    jacobi.workspace_init(&direct, &s)
    defer jacobi.workspace_destroy(&direct)
    jacobi.workspace_init(&captured, &s)
    defer jacobi.workspace_destroy(&captured)
    for i in 0..<len(s.levels) {
        cuda.gpu_mat_upload(direct.levels[i].inv_diag, &s.inv_diag_cpu[i])
        cuda.gpu_mat_upload(captured.levels[i].inv_diag, &s.inv_diag_cpu[i])
    }
    b := cuda.gpu_mat_new(h, w, 5)
    x := cuda.gpu_mat_new(h, w, 5)
    defer cuda.gpu_mat_destroy(b)
    defer cuda.gpu_mat_destroy(x)
    cuda.gpu_mat_upload(b, &rhs)

    tol :: f32(1e-5)
    gpumg.fill(x, 0, w, h)
    testing.expect(t, jacobi.solve(&s, &direct, b, x, max_iter = 0, tol = tol) == 0)
    cuda.gpu_mat_download(x, &got)
    for value in cv.pixels(got) do testing.expect(t, value == 0)
    testing.expect(t, jacobi.solve(&s, &direct, b, x, 30, tol) > 0)
    cuda.gpu_mat_download(x, &got)
    for i in 0..<w*h do testing.expect(t, abs(got.data[i] - want(i%w, i/w)) < 1e-4)

    // Diagonal PCG must use only the fine stencil and its inverse diagonal.
    gpumg.fill(x, 0, w, h)
    testing.expect(t, jacobi.solve(&s, &direct, b, x, 30, tol, diagonal = true) > 0)
    cuda.gpu_mat_download(x, &got)
    for i in 0..<w*h do testing.expect(t, abs(got.data[i] - want(i%w, i/w)) < 1e-4)

    graph := jacobi.capture_iterations(&s, &captured, x, 30, tol)
    defer gpumg.conditional_destroy(graph)
    stream := gpumg.stream_create()
    gpumg.capture_begin(stream)
    jacobi.prepare(&s, &captured, b, x, tol, stream)
    prefix := gpumg.capture_end(stream)
    gpumg.stream_destroy(stream)
    defer gpumg.graph_destroy(nil, prefix)
    gpumg.conditional_add_before(graph, prefix)
    gpumg.conditional_reinstantiate(graph)

    gpumg.fill(x, 0, w, h)
    gpumg.conditional_launch(graph)
    iterations, converged := jacobi.graph_status(&captured)
    testing.expect(t, converged && iterations > 0 && iterations <= 30)
    cuda.gpu_mat_download(x, &got)
    for i in 0..<w*h do testing.expect(t, abs(got.data[i] - want(i%w, i/w)) < 1e-4)

    // An exact nonzero warm start must skip the loop, not divide by p^T A p = 0.
    for i in 0..<w*h do got.data[i] = want(i%w, i/w)
    cuda.gpu_mat_upload(x, &got)
    gpumg.conditional_launch(graph)
    iterations, converged = jacobi.graph_status(&captured)
    testing.expect(t, converged && iterations == 0)
    cuda.gpu_mat_download(b, &got)
    for i in 0..<w*h do testing.expect(t, got.data[i] == rhs.data[i])
    cuda.gpu_mat_download(x, &got)
    for i in 0..<w*h do testing.expect(t, got.data[i] == want(i%w, i/w))

    gpumg.fill(b, 0, w, h)
    gpumg.conditional_launch(graph)
    iterations, converged = jacobi.graph_status(&captured)
    testing.expect(t, converged && iterations == 0)
    cuda.gpu_mat_download(x, &got)
    for value in cv.pixels(got) do testing.expect(t, value == 0)
}
