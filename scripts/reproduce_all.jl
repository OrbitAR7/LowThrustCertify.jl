# Regenerate every number and figure in results/.
#
#   julia --project=scripts scripts/reproduce_all.jl [threads]

threads = isempty(ARGS) ? 4 : parse(Int, ARGS[1])
run_script(name, args...) = run(addenv(`$(Base.julia_cmd()) -t$threads --project=$(@__DIR__) $(joinpath(@__DIR__, name)) $args`,
                                           "OMP_NUM_THREADS" => "1", "OPENBLAS_NUM_THREADS" => "1"))

run_script("benchmarks.jl")
run_script("certification.jl", "mesh", "cold")
run_script("figures.jl")
run_script("summary.jl")
