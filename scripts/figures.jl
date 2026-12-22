# Figures. Writes results/figures/*.{pdf,png}.
#
#   julia -t4 --project=scripts scripts/figures.jl
#
# two_methods: the three transfers, and thrust and switching function from both
#              methods (solved here, on 60 intervals)
# mesh:        costate error and extra fuel against mesh size for the converged
#              runs in results/mesh_sweep.csv

include("common.jl")
using CairoMakie

const INK = "#191919"
const INK2 = "#666666"
const INDIRECT = "#257de0"
const CONVEX = "#f47230"
const THIRD = "#00b894"
const INTERVALS = 60

set_theme!(Theme(fontsize = 13, font = "Helvetica",
                 Axis = (xgridcolor = (:black, 0.07), ygridcolor = (:black, 0.07), topspinevisible = false,
                         rightspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2,
                         xtickcolor = INK2, ytickcolor = INK2, xticklabelcolor = INK2, yticklabelcolor = INK2,
                         xlabelcolor = INK, ylabelcolor = INK, titlecolor = INK, titlefont = :bold)))

function save_both(name, fig)
    for ext in ("pdf", "png")
        save(joinpath(FIGURES, "$name.$ext"), fig; px_per_unit = ext == "png" ? 2 : 1)
    end
    println("wrote results/figures/$name")
end

"Coast arcs and thrust arcs as separate lines, broken with NaN."
function arcs(p, e, project; n = 3000)
    ts = range(0, p.tf, length = n)
    on, off = Point2f[], Point2f[]
    for t in ts
        y = e.solution(t)
        q = project(y)
        burning = switching_function(p, y) < 0
        push!(on, burning ? q : Point2f(NaN, NaN))
        push!(off, burning ? Point2f(NaN, NaN) : q)
    end
    return on, off
end

function two_methods()
    p = l2_to_l1_halo()
    extremals = halo_extremals(p)
    times = collect(range(0, p.tf, length = INTERVALS + 1))
    solved = Vector{Any}(undef, 3)
    Threads.@threads for i in 1:3
        s = solve_convex(p, times, sample_extremal(p, extremals[i], times)...)
        solved[i] = (s, certify(p, s))
    end
    μ, L = p.field.μ, p.units.length_km / 1e3
    fig = Figure(size = (1180, 860))
    middles = [(times[k] + times[k+1]) / 2 for k in 1:INTERVALS]
    heights = [e.solution(t)[2] * L for e in extremals for t in range(0, p.tf, length = 500)]
    ylimits = (minimum(heights) - 10, maximum(heights) + 10)
    for i in 1:3
        e = extremals[i]
        s, c = solved[i]
        ax = Axis(fig[1, i]; aspect = DataAspect(), xlabel = "x from the Moon (10³ km)",
                  ylabel = i == 1 ? "y (10³ km)" : "",
                  title = @sprintf("%.2f kg of fuel", fuel_kg(p, final_mass(e))), limits = (-85, 85, ylimits...))
        on, off = arcs(p, e, y -> Point2f((y[1] - 1 + μ) * L, y[2] * L))
        lines!(ax, off; color = "#a0a0a0", linewidth = 1.8)
        lines!(ax, on; color = INK, linewidth = 4)
        scatter!(ax, [Point2f(0, 0)]; color = "#c9c9c9", strokecolor = INK2, strokewidth = 1, markersize = 14)
        for (x, name) in ((p.x0, "start"), (p.xf, "target"))
            q = Point2f((x[1] - 1 + μ) * L, x[2] * L)
            scatter!(ax, [q]; color = :white, strokecolor = INK, strokewidth = 1.8, markersize = 10)
            text!(ax, q; text = name, color = INK2, fontsize = 12, offset = (8, name == "start" ? 8 : -18))
        end

        t = range(0, p.tf, length = 4000)
        S = [switching_function(p, e.solution(τ)) for τ in t]
        ax2 = Axis(fig[2, i]; ylabel = i == 1 ? "Throttle" : "", limits = (0, days(p, p.tf), -0.08, 1.12),
                   xticklabelsvisible = false, yticks = [0, 0.5, 1])
        lines!(ax2, days.(Ref(p), t), Float64.(S .< 0); color = INDIRECT, linewidth = 2)
        scatter!(ax2, days.(Ref(p), middles), s.level ./ p.tmax; color = CONVEX, markersize = 8,
                 strokecolor = :white, strokewidth = 0.8)
        ax3 = Axis(fig[3, i]; xlabel = "Days", ylabel = i == 1 ? "Switching function" : "",
                   limits = (0, days(p, p.tf), nothing, nothing))
        hlines!(ax3, [0]; color = INK2, linewidth = 1.5, linestyle = :dash)
        lines!(ax3, days.(Ref(p), t), S; color = INDIRECT, linewidth = 2)
        scatter!(ax3, days.(Ref(p), middles), c.switching; color = CONVEX, markersize = 8, strokecolor = :white,
                 strokewidth = 0.8)
        linkxaxes!(ax2, ax3)
        println(PUBLISHED_HALO[i].fuel, " converged ", s.converged, " certified ", c.certified)
    end
    Legend(fig[4, 1:3],
           [LineElement(color = INK, linewidth = 4), LineElement(color = "#a0a0a0", linewidth = 1.8),
            LineElement(color = INDIRECT, linewidth = 2),
            MarkerElement(color = CONVEX, marker = :circle, markersize = 10)],
           ["thrusting", "coasting", "indirect shooting", "convex programming ($INTERVALS intervals)"];
           orientation = :horizontal, framevisible = false, labelcolor = INK)
    rowsize!(fig.layout, 1, Relative(0.45))
    rowsize!(fig.layout, 2, Relative(0.16))
    save_both("two_methods", fig)
end

function mesh()
    rows = read_csv(joinpath(RESULTS, "mesh_sweep.csv"))
    fig = Figure(size = (1000, 460))
    ticks = [10, 20, 40, 80, 160]
    axis(col, title, ylabel) = Axis(fig[1, col]; xscale = log10, yscale = log10, xlabel = "Intervals", ylabel, title,
                                    xticks = (ticks, string.(ticks)))
    a = axis(1, "Costate error", "Relative error of the initial costates")
    b = axis(2, "Fuel above the indirect solution", "Extra fuel (kg)")
    style = ((INDIRECT, :circle), (CONVEX, :rect), (THIRD, :utriangle))
    for (i, ref) in enumerate(PUBLISHED_HALO)
        color, marker = style[i]
        mine = [r for r in rows if num(r, "solution_kg") == ref.fuel && r["converged"] == "true"]
        N = [num(r, "intervals") for r in mine]
        ok = [r["certified"] == "true" for r in mine]
        for (ax, name) in ((a, "costate_error"), (b, "extra_fuel_kg"))
            v = [num(r, name) for r in mine]
            lines!(ax, N, v; color, linewidth = 2)
            scatter!(ax, N, v; color = [o ? color : "#ffffff" for o in ok], strokecolor = color, strokewidth = 2,
                     markersize = 11, marker)
        end
    end
    guide = [10.0, 160.0]
    lines!(a, guide, 0.5 * (guide / 10) .^ -1; color = INK2, linewidth = 1.5, linestyle = :dash)
    text!(a, 13, 0.5 * 10 / 13 * 1.12; text = "first order", color = INK2, fontsize = 12)
    lines!(b, guide, 4.5 * (guide / 10) .^ -2; color = INK2, linewidth = 1.5, linestyle = :dash)
    text!(b, 20, 4.5 / 4 * 1.25; text = "second order", color = INK2, fontsize = 12)
    entries = Any[[LineElement(color = c, linewidth = 2), MarkerElement(color = c, marker = m, markersize = 11)]
                  for (c, m) in style]
    push!(entries, MarkerElement(color = "#ffffff", strokecolor = INK, strokewidth = 2, marker = :circle, markersize = 11))
    Legend(fig[2, 1:2], entries,
           [[@sprintf("%.2f kg solution", r.fuel) for r in PUBLISHED_HALO]; "hollow: check not passed"];
           orientation = :horizontal, framevisible = false, labelcolor = INK)
    save_both("mesh", fig)
end

"mesh" in ARGS || two_methods()              # pass `mesh` to redraw only that one
mesh()
