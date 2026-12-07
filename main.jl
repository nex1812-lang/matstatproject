import Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate(; allow_autoprecomp=false)
using CSV, DataFrames, Statistics, Distributions, HypothesisTests, LinearAlgebra, SHA
ENV["GKSwstype"] = "100"
using Plots

root = @__DIR__
out = joinpath(root, "results")
fig = joinpath(root, "figures")
mkpath(out)
mkpath(fig)
raw = CSV.read(joinpath(root, "data", "result_data_n_2.csv"), DataFrame)
data = filter(r -> isequal(r.ITTFL, "ДА"), raw)
@assert nrow(raw) == length(unique(raw.SUBJID))
@assert all(data.V1_RANDOMIZED .== "ДА")
@assert all(data.TRT01P .== data.V1_RAND_ARM)
data = select(data, :SUBJID, :TRT01P, :ITTFL, :V1_AGE, :V1_SEX,
    :V1_NIHSS_VALUE, :V4_NIHSS_VALUE, :V4_VISDY, :V4_NIHSS_CHG,
    :CTEND_REASON, :CTEND_ALIVE, :CTEND_DEATHDY, :CTEND_DTH120)
@assert Set(data.TRT01P) == Set(["Препарат", "Плацебо"])
@assert Set(data.V1_SEX) == Set(["Ж", "М"])
@assert !any(ismissing, data.V1_AGE)
data.TRT_DRUG = Int.(data.TRT01P .== "Препарат")
data.SEX_FEMALE = Int.(data.V1_SEX .== "Ж")
age_mean, age_sd = mean(data.V1_AGE), std(data.V1_AGE)
data.AGE_Z = (data.V1_AGE .- age_mean) ./ age_sd
data.DELTA_NIHSS = data.V4_NIHSS_VALUE .- data.V1_NIHSS_VALUE
data.PAIR_NIHSS = .!ismissing.(data.DELTA_NIHSS)
data.BOCF_IMPUTED = ismissing.(data.V4_NIHSS_VALUE)
data.NIHSS_V4_BOCF = coalesce.(data.V4_NIHSS_VALUE, data.V1_NIHSS_VALUE)
data.DELTA_NIHSS_BOCF = data.NIHSS_V4_BOCF .- data.V1_NIHSS_VALUE
@assert all(data.DELTA_NIHSS_BOCF[data.BOCF_IMPUTED] .== 0)
@assert data.NIHSS_V4_BOCF[data.PAIR_NIHSS] == data.V4_NIHSS_VALUE[data.PAIR_NIHSS]
@assert all(isequal.(data.DELTA_NIHSS, data.V4_NIHSS_CHG))
for f in [:V1_NIHSS_VALUE, :V4_NIHSS_VALUE]
    @assert all(x -> 0 <= x <= 42, skipmissing(data[!, f]))
end
pairs = data[data.PAIR_NIHSS, :]
@assert !any(coalesce.(pairs.CTEND_DEATHDY .< pairs.V4_VISDY, false))
groups = ["Препарат", "Плацебо"]
save(name, df) = CSV.write(joinpath(out, name * ".csv"), df; bom=true)
save("analytic_data", data)
save("analytic_dictionary", CSV.read(joinpath(root, "data", "analytic_dictionary.csv"), DataFrame))
save("complete_pairs", pairs)
save("standardization", DataFrame(variable=["V1_AGE"], n=[nrow(data)], mean=[age_mean], sd=[age_sd]))

function describe(x)
    a = Float64.(collect(skipmissing(x)))
    n = length(a)
    m, s = mean(a), std(a)
    q1, med, q3 = quantile(a, [0.25, 0.5, 0.75])
    margin = quantile(TDist(n-1), 0.975) * s / sqrt(n)
    skew = mean((a .- m).^3) / mean((a .- m).^2)^1.5
    outside = count(v -> v < q1-1.5*(q3-q1) || v > q3+1.5*(q3-q1), a)
    (;n, missing=length(x)-n, mean=m, sd=s, median=med, q1, q3,
        min=minimum(a), max=maximum(a), ci_low=m-margin, ci_high=m+margin,
        skewness=skew, tukey_outside=outside)
end

desc = DataFrame()
for (population, frame, fields) in [
    ("ITT", data, [:V1_AGE, :V1_NIHSS_VALUE, :V4_NIHSS_VALUE, :DELTA_NIHSS]),
    ("Pairs", pairs, [:V1_AGE, :V1_NIHSS_VALUE, :V4_NIHSS_VALUE, :DELTA_NIHSS, :V4_VISDY])]
    for g in vcat(["Все"], groups), f in fields
        sub = g == "Все" ? frame : frame[frame.TRT01P .== g, :]
        push!(desc, merge((;population, group=g, variable=String(f)), describe(sub[!, f])); cols=:union)
    end
end
save("descriptive", desc)

flow = DataFrame()
sex = DataFrame()
for g in vcat(["Все"], groups)
    sub = g == "Все" ? data : data[data.TRT01P .== g, :]
    absent = .!sub.PAIR_NIHSS
    push!(flow, (;group=g, n=nrow(sub), pairs=sum(sub.PAIR_NIHSS), missing=sum(absent),
        missing_death=count(absent .& coalesce.(sub.CTEND_REASON .== "Смерть", false)),
        missing_dropout=count(absent .& coalesce.(sub.CTEND_REASON .== "Выбывание", false)),
        missing_unknown=count(absent .& ismissing.(sub.CTEND_REASON)),
        death120=count(isequal(1), sub.CTEND_DTH120),
        paired_death120=count(sub.PAIR_NIHSS .& coalesce.(sub.CTEND_DTH120 .== 1, false))))
    for level in ["Ж", "М"]
        n = count(==(level), sub.V1_SEX)
        push!(sex, (;group=g, sex=level, n, percent=100*n/nrow(sub)))
    end
end
save("flow", flow)
save("sex", sex)

function welch(x, y)
    a, b = Float64.(collect(skipmissing(x))), Float64.(collect(skipmissing(y)))
    t = UnequalVarianceTTest(a, b)
    ci = confint(t)
    (;n1=length(a), n0=length(b), difference=mean(a)-mean(b),
        ci_low=ci[1], ci_high=ci[2], statistic=t.t, df=t.df, p=pvalue(t),
        smd=(mean(a)-mean(b))/sqrt((var(a)+var(b))/2))
end
function chi_result(mat)
    expected = sum(mat; dims=2) * sum(mat; dims=1) / sum(mat)
    @assert minimum(expected) >= 5
    t = ChisqTest(mat)
    (;statistic=t.stat, df=(size(mat,1)-1)*(size(mat,2)-1), p=pvalue(t), min_expected=minimum(expected))
end
function holm(p)
    adjusted = zeros(length(p))
    running = 0.0
    for (i,j) in enumerate(sortperm(p))
        running = max(running, (length(p)-i+1)*p[j])
        adjusted[j] = min(1.0, running)
    end
    adjusted
end

baseline = DataFrame()
for f in [:V1_AGE, :V1_NIHSS_VALUE]
    x = data[data.TRT01P .== groups[1], f]
    y = data[data.TRT01P .== groups[2], f]
    push!(baseline, merge((;variable=String(f)), welch(x,y)); cols=:union)
end
sexmat = [count((data.V1_SEX .== level) .& (data.TRT01P .== g)) for level in ["Ж","М"], g in groups]
sextest = chi_result(sexmat)
adjusted = holm(vcat(baseline.p, sextest.p))
baseline.p_holm = adjusted[1:2]
save("baseline_tests", baseline)
save("sex_test", DataFrame([merge(sextest, (;p_holm=adjusted[3]))]))

missing_desc = DataFrame()
for complete in [true, false], f in [:V1_AGE, :V1_NIHSS_VALUE]
    push!(missing_desc, merge((;complete, variable=String(f)), describe(data[data.PAIR_NIHSS .== complete, f])); cols=:union)
end
save("missing_descriptive", missing_desc)
missingmat = [count((data.PAIR_NIHSS .== level) .& (data.TRT01P .== g)) for level in [true,false], g in groups]
save("missing_test", DataFrame([chi_result(missingmat)]))

drug = pairs[pairs.TRT01P .== groups[1], :]
placebo = pairs[pairs.TRT01P .== groups[2], :]
primary = DataFrame([welch(drug.DELTA_NIHSS, placebo.DELTA_NIHSS)])
save("welch_unadjusted_observed", primary)
paired_tests = DataFrame()
for g in groups
    x = Float64.(pairs[pairs.TRT01P .== g, :DELTA_NIHSS])
    t = OneSampleTTest(x)
    ci = confint(t)
    push!(paired_tests, (;group=g, n=length(x), mean_change=mean(x),
        ci_low=ci[1], ci_high=ci[2], statistic=t.t, df=length(x)-1, p=pvalue(t)))
end
paired_tests.p_holm = holm(paired_tests.p)
save("paired_tests", paired_tests)
mw = ApproximateMannWhitneyUTest(Float64.(drug.DELTA_NIHSS), Float64.(placebo.DELTA_NIHSS))
save("rank_test", DataFrame(u=[mw.U], p=[pvalue(mw)]))

X = hcat(ones(nrow(pairs)), pairs.TRT_DRUG, pairs.V1_NIHSS_VALUE, pairs.AGE_Z, pairs.SEX_FEMALE)
y = Float64.(pairs.V4_NIHSS_VALUE)
beta = X \ y
residuals = y - X*beta
bread = inv(X'X)
leverage = vec(sum((X*bread).*X; dims=2))
vcov_hc3 = bread * (X' * Diagonal((residuals ./ (1 .- leverage)).^2) * X) * bread
se = sqrt.(diag(vcov_hc3))
df = length(y) - size(X,2)
critical = quantile(TDist(df), 0.975)
model = DataFrame(term=["Intercept","TRT_DRUG","V1_NIHSS_VALUE","AGE_Z","SEX_FEMALE"],
    estimate=beta, se_hc3=se, ci_low=beta-critical*se, ci_high=beta+critical*se,
    statistic=beta./se, p=2 .* ccdf.(TDist(df), abs.(beta./se)))
save("ancova_hc3", model)
save("model_diagnostics", DataFrame(n=[length(y)], df=[df], max_leverage=[maximum(leverage)],
    residual_sd=[std(residuals)], r2=[1-sum(residuals.^2)/sum((y.-mean(y)).^2)]))
save("model_residuals", DataFrame(fitted=X*beta, residual=residuals))

packages = DataFrame(name=String[], version=String[], direct=Bool[])
for (_, info) in Pkg.dependencies()
    push!(packages, (info.name, isnothing(info.version) ? "stdlib" : string(info.version), info.is_direct_dep))
end
sort!(packages, :name)
save("packages", packages)
open(joinpath(out, "provenance.txt"), "w") do io
    println(io, "Julia ", VERSION)
    println(io, "Source SHA256: ", bytes2hex(sha256(read(joinpath(root,"data","result_data_n_2.csv")))))
    println(io, "Raw rows: ", nrow(raw), "; raw columns: ", ncol(raw))
    println(io, "ITT rows: ", nrow(data), "; paired rows: ", nrow(pairs))
    println(io, "SD uses n-1; quantiles type 7; mean CI uses Student t, 95%.")
    println(io, "Main method: ANCOVA adjusted for baseline NIHSS, age and sex; observed and BOCF scenarios reported separately.")
    println(io, "ANCOVA: OLS with HC3 standard errors, t reference with n-p df. BOCF sets missing endpoint to baseline; it is not an observed post-death measurement.")
end

default(fontfamily="Arial", size=(1100,650), dpi=160, guidefontsize=13,
    tickfontsize=11, legendfontsize=11, titlefontsize=15, margin=6Plots.mm)
colors = ["#246A8C", "#C47B38"]
for (name, variable, xlabel, bins) in [
    ("age", :V1_AGE, "Возраст, лет", 38:4:86),
    ("baseline", :V1_NIHSS_VALUE, "NIHSS на первом визите, баллы", 2.5:2:30.5)]
    p = plot(xlabel=xlabel, ylabel="Доля внутри группы", legend=:topright)
    for (g,c) in zip(groups,colors)
        histogram!(p, data[data.TRT01P .== g, variable]; bins=bins, normalize=:probability,
            alpha=0.5, color=c, label=g, linecolor=:white)
    end
    savefig(p, joinpath(fig,name*".png"))
end
p = plot(xlabel="Изменение NIHSS V4 − V1, баллы", ylabel="Доля внутри группы", legend=:topleft)
for (g,c) in zip(groups,colors)
    histogram!(p, pairs[pairs.TRT01P .== g,:DELTA_NIHSS]; bins=-18.5:2:19.5,
        normalize=:probability, alpha=0.5, color=c, label=g, linecolor=:white)
end
vline!(p,[0];label="Без изменения",color=:black,linestyle=:dash)
savefig(p,joinpath(fig,"change.png"))
p = plot(xticks=([1,2],["Первый визит","Четвёртый визит"]), xlims=(0.8,2.2),
    ylabel="Средний NIHSS, баллы", legend=:topright)
for (g,c) in zip(groups,colors)
    sub=pairs[pairs.TRT01P .== g,:]
    summaries=[describe(sub[!,f]) for f in [:V1_NIHSS_VALUE,:V4_NIHSS_VALUE]]
    plot!(p,[1,2],[s.mean for s in summaries]; yerror=[s.ci_high-s.mean for s in summaries],
        label=g*" (n="*string(nrow(sub))*")",color=c,marker=:circle,linewidth=3)
end
savefig(p,joinpath(fig,"dynamics.png"))
f=flow[flow.group .!= "Все",:]
p=bar(1:2,100 .* f.missing ./ f.n;xticks=(1:2,groups),xlims=(0.4,2.6),
    label=false,color=colors,ylabel="Нет конечной оценки, %",ylims=(0,30),bar_width=0.55)
for i in 1:2
    annotate!(p,i,100*f.missing[i]/f.n[i]+1.5,text(string(f.missing[i])*" из "*string(f.n[i]),11))
end
savefig(p,joinpath(fig,"missing.png"))
p=scatter(X*beta,residuals;label=false,alpha=0.35,markersize=3,color=colors[1],
    xlabel="Предсказанный NIHSS на V4",ylabel="Остаток модели, баллы")
hline!(p,[0];color=:black,label=false,linestyle=:dash)
savefig(p,joinpath(fig,"residuals.png"))
println("Готово: ", nrow(data), " пациентов; ", nrow(pairs), " полных пар.")
show(stdout, MIME("text/plain"), primary)
println("\nРезультаты: ", out)


using CSV, DataFrames, Statistics, Distributions, Plots
ENV["GKSwstype"] = "100"

let
    d = CSV.read(joinpath(@__DIR__, "results", "analytic_data.csv"), DataFrame)
    complete = d[.!ismissing.(d.DELTA_NIHSS), :]
    groups = ["Препарат", "Плацебо"]
    palette = ["#246A8C", "#C47B38"]
    destination = joinpath(@__DIR__, "figures")
    mkpath(destination)
    @assert nrow(d) == 700
    @assert nrow(complete) == 560
    @assert all(isequal.(complete.DELTA_NIHSS,
        complete.V4_NIHSS_VALUE .- complete.V1_NIHSS_VALUE))
    default(fontfamily="Arial", size=(1100, 650), dpi=180,
        guidefontsize=15, tickfontsize=13, legendfontsize=13,
        titlefontsize=15, margin=7Plots.mm, framestyle=:box,
        background_color=:white, gridalpha=0.15)

    p = plot(xlabel="Возраст, лет", ylabel="Доля внутри группы, %",
        xlims=(44.5, 76.5), xticks=45:4:77,
        ylims=(0, 0.25), yticks=(0:0.05:0.25, string.(0:5:25)),
        legend=:topleft)
    for (g, c) in zip(groups, palette)
        values = d[d.TRT01P .== g, :V1_AGE]
        histogram!(p, values; bins=44.5:4:76.5, normalize=:probability,
            fillalpha=0.35, linealpha=1, linewidth=1.2,
            color=c, linecolor=c, label=g * " (n=" * string(length(values)) * ")")
    end
    savefig(p, joinpath(destination, "section3_age.png"))

    p = plot(xticks=(1:2, ["Препарат\n(n=349)", "Плацебо\n(n=351)"]),
        xlims=(0.4, 2.6), ylims=(0, 22), yticks=0:2:22,
        ylabel="NIHSS на первом визите, баллы", legend=false)
    for (i, g) in enumerate(groups)
        values = Float64.(d[d.TRT01P .== g, :V1_NIHSS_VALUE])
        q1, median_value, q3 = quantile(values, [0.25, 0.5, 0.75])
        iqr = q3 - q1
        low = minimum(filter(x -> x >= q1 - 1.5iqr, values))
        high = maximum(filter(x -> x <= q3 + 1.5iqr, values))
        outsiders = filter(x -> x < low || x > high, values)
        rectangle = Shape([i-0.25, i+0.25, i+0.25, i-0.25], [q1, q1, q3, q3])
        plot!(p, rectangle; color=palette[i], fillalpha=0.30,
            linecolor=palette[i], linewidth=2, label=false)
        plot!(p, [i, i], [low, q1]; color=palette[i], linewidth=2, label=false)
        plot!(p, [i, i], [q3, high]; color=palette[i], linewidth=2, label=false)
        plot!(p, [i-0.14, i+0.14], [low, low]; color=palette[i], linewidth=2, label=false)
        plot!(p, [i-0.14, i+0.14], [high, high]; color=palette[i], linewidth=2, label=false)
        plot!(p, [i-0.25, i+0.25], [median_value, median_value];
            color=palette[i], linewidth=4, label=false)
        annotate!(p, i+0.40, median_value,
            text(string(Int(median_value)), 13, palette[i]))
        if !isempty(outsiders)
            scatter!(p, fill(i, length(outsiders)), outsiders;
                color=palette[i], markersize=4, label=false)
        end
    end
    savefig(p, joinpath(destination, "section3_baseline_box.png"))

    p = plot(xlabel="Изменение NIHSS: четвёртый визит минус первый, баллы",
        ylabel="Доля внутри группы, %", xlims=(-17.5, 17.5),
        xticks=-16:4:16, ylims=(0, 0.22),
        yticks=(0:0.05:0.20, string.(0:5:20)), legend=:topright)
    for (g, c) in zip(groups, palette)
        values = complete[complete.TRT01P .== g, :DELTA_NIHSS]
        histogram!(p, values; bins=-17.5:1:17.5, normalize=:probability,
            fillalpha=0.35, linealpha=1, linewidth=1.2,
            color=c, linecolor=c, label=g * " (n=" * string(length(values)) * ")")
    end
    vline!(p, [0]; color="#333333", linestyle=:dash, linewidth=1.5,
        label="Без изменения")
    savefig(p, joinpath(destination, "section3_change.png"))

    p = plot(xticks=([1, 2], ["Первый визит", "Четвёртый визит"]),
        xlims=(0.75, 2.25), ylims=(0, 14), yticks=0:2:14,
        ylabel="Средний NIHSS и 95% ДИ, баллы", legend=:bottomleft)
    for (g, c) in zip(groups, palette)
        sub = complete[complete.TRT01P .== g, :]
        means = [mean(sub[!, f]) for f in [:V1_NIHSS_VALUE, :V4_NIHSS_VALUE]]
        margins = [quantile(TDist(nrow(sub)-1), 0.975) * std(sub[!, f]) / sqrt(nrow(sub))
            for f in [:V1_NIHSS_VALUE, :V4_NIHSS_VALUE]]
        plot!(p, [1, 2], means; yerror=margins,
            color=c, marker=:circle, markersize=6, linewidth=3,
            label=g * " (n=" * string(nrow(sub)) * ")")
    end
    savefig(p, joinpath(destination, "section3_dynamics.png"))

    sizes = [count(==(g), d.TRT01P) for g in groups]
    absent = [count(ismissing, d[d.TRT01P .== g, :V4_NIHSS_VALUE]) for g in groups]
    percentages = 100 .* absent ./ sizes
    p = bar(1:2, percentages; xticks=(1:2, groups), xlims=(0.4, 2.6),
        ylims=(0, 30), yticks=0:5:30, bar_width=0.5,
        color=palette, linecolor=palette, fillalpha=0.85, label=false,
        ylabel="Нет конечной оценки NIHSS, %")
    for i in 1:2
        label = replace(string(round(percentages[i], digits=1)), "." => ",") *
            "%\n" * string(absent[i]) * " из " * string(sizes[i])
        annotate!(p, i, percentages[i]+2.6, text(label, 13, "#222222"))
    end
    savefig(p, joinpath(destination, "section3_missing.png"))
    println("Построены 5 графиков раздела 3: ", destination)
end


direction = DataFrame()
for g in vcat(["Все"], groups)
    sub = g == "Все" ? pairs : pairs[pairs.TRT01P .== g, :]
    for (label, condition) in [("Снижение", x -> x < 0),
        ("Без изменения", x -> x == 0), ("Повышение", x -> x > 0)]
        total = count(condition, sub.DELTA_NIHSS)
        push!(direction, (;group=g, change=label, n=total,
            denominator=nrow(sub), percent=100*total/nrow(sub)))
    end
end
save("direction_summary", direction)
endpoint_summary = desc[(desc.population .== "Pairs") .&
    in.(desc.variable, Ref(["V1_NIHSS_VALUE", "V4_NIHSS_VALUE", "DELTA_NIHSS"])), :]
save("endpoint_summary", endpoint_summary)

residual_bins = DataFrame()
fitted = X * beta
edges = quantile(fitted, [0.0, 0.25, 0.5, 0.75, 1.0])
for i in 1:4
    ix = (fitted .>= edges[i]) .&
        (i == 4 ? fitted .<= edges[i+1] : fitted .< edges[i+1])
    push!(residual_bins, (;bin=i, n=sum(ix), fitted_mean=mean(fitted[ix]),
        residual_mean=mean(residuals[ix]), residual_sd=std(residuals[ix])))
end
save("residual_bins", residual_bins)
println("Таблицы конечных точек и направления изменений сохранены.")

function fit_ancova(frame, outcome; sex=true, interaction=:none)
    X = hcat(ones(nrow(frame)), frame.TRT_DRUG, frame.V1_NIHSS_VALUE, frame.AGE_Z)
    terms = ["Intercept", "TRT_DRUG", "V1_NIHSS_VALUE", "AGE_Z"]
    if sex
        X = hcat(X, frame.SEX_FEMALE)
        push!(terms, "SEX_FEMALE")
    end
    if interaction == :sex
        X = hcat(X, frame.TRT_DRUG .* frame.SEX_FEMALE)
        push!(terms, "TRT_DRUG_x_SEX_FEMALE")
    elseif interaction == :baseline
        X = hcat(X, frame.TRT_DRUG .* (frame.V1_NIHSS_VALUE .- mean(frame.V1_NIHSS_VALUE)))
        push!(terms, "TRT_DRUG_x_BASELINE_CENTERED")
    end
    y = Float64.(frame[!, outcome])
    b = X \ y
    e = y - X*b
    A = inv(X'X)
    h = vec(sum((X*A).*X; dims=2))
    @assert rank(X) == size(X,2)
    @assert all(h .< 1)
    V = A * (X' * Diagonal((e ./ (1 .- h)).^2) * X) * A
    se = sqrt.(diag(V))
    df = length(y)-size(X,2)
    conventional_se = sqrt.(diag(A) .* (sum(e.^2)/df))
    critical = quantile(TDist(df), 0.975)
    table = DataFrame(term=terms, estimate=b, se_hc3=se,
        ci_low=b-critical*se, ci_high=b+critical*se,
        t=b./se, df=fill(df,length(b)), p=2 .* ccdf.(TDist(df), abs.(b./se)),
        se_classical=conventional_se,
        p_classical=2 .* ccdf.(TDist(df), abs.(b./conventional_se)))
    (;table, X, y, b, e, V, h, df)
end

case_summary = DataFrame()
model_comparison = DataFrame()
interaction_tests = DataFrame()
sex_description = DataFrame()
for (scenario, frame, outcome, delta) in [
    ("Observed", pairs, :V4_NIHSS_VALUE, :DELTA_NIHSS),
    ("BOCF", data, :NIHSS_V4_BOCF, :DELTA_NIHSS_BOCF)]
    full = fit_ancova(frame, outcome)
    reduced = fit_ancova(frame, outcome; sex=false)
    save("ancova_"*lowercase(scenario), full.table)
    save("ancova_without_sex_"*lowercase(scenario), reduced.table)
    for (label, fit) in [("С полом", full), ("Без пола", reduced)]
        r = fit.table[fit.table.term .== "TRT_DRUG", :][1,:]
        push!(model_comparison, (;scenario, model=label, n=nrow(frame),
            effect=r.estimate, se_hc3=r.se_hc3, ci_low=r.ci_low, ci_high=r.ci_high,
            F_hc3=r.t^2, df1=1, df2=fit.df, p=r.p, p_classical=r.p_classical))
    end
    for interaction in [:sex, :baseline]
        fit = fit_ancova(frame, outcome; interaction)
        save("ancova_interaction_"*string(interaction)*"_"*lowercase(scenario), fit.table)
        r = fit.table[end,:]
        push!(interaction_tests, (;scenario, interaction=string(interaction),
            estimate=r.estimate, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p))
    end
    for g in vcat(["Все"], groups)
        sub = g == "Все" ? frame : frame[frame.TRT01P .== g,:]
        push!(case_summary, (;scenario, group=g, n=nrow(sub),
            imputed=sum(sub.BOCF_IMPUTED), baseline_mean=mean(sub.V1_NIHSS_VALUE),
            endpoint_mean=mean(sub[!,outcome]), endpoint_sd=std(sub[!,outcome]),
            change_mean=mean(sub[!,delta]), change_sd=std(sub[!,delta]),
            change_median=median(sub[!,delta])))
    end
    for level in ["Ж","М"], g in groups
        sub = frame[(frame.V1_SEX .== level) .& (frame.TRT01P .== g),:]
        push!(sex_description, (;scenario, group=g, sex=level, n=nrow(sub),
            baseline_mean=mean(sub.V1_NIHSS_VALUE), endpoint_mean=mean(sub[!,outcome]),
            change_mean=mean(sub[!,delta])))
    end
end
save("scenario_descriptive", case_summary)
save("ancova_comparison", model_comparison)
save("interaction_tests_exploratory", interaction_tests)
save("sex_descriptive_by_scenario", sex_description)

death_audit = DataFrame()
for g in vcat(["Все"], groups)
    sub = g == "Все" ? data : data[data.TRT01P .== g,:]
    missing_endpoint = ismissing.(sub.V4_NIHSS_VALUE)
    death = coalesce.(sub.CTEND_ALIVE .== 0, false)
    death120 = coalesce.(sub.CTEND_DTH120 .== 1, false)
    reason_death = coalesce.(sub.CTEND_REASON .== "Смерть", false)
    @assert death == death120 == reason_death
    push!(death_audit, (;group=g, n=nrow(sub), missing_endpoint=sum(missing_endpoint),
        death_all=sum(death), death_percent=100*mean(death),
        death_missing=sum(death .& missing_endpoint), death_observed=sum(death .& .!missing_endpoint),
        dropout_missing=count(missing_endpoint .& coalesce.(sub.CTEND_REASON .== "Выбывание",false)),
        unknown_missing=count(missing_endpoint .& ismissing.(sub.CTEND_REASON))))
end
save("death_and_missing_audit", death_audit)
imputed = data[data.BOCF_IMPUTED, [:SUBJID,:TRT01P,:V1_NIHSS_VALUE,:V4_NIHSS_VALUE,
    :NIHSS_V4_BOCF,:DELTA_NIHSS_BOCF,:CTEND_REASON,:CTEND_ALIVE]]
@assert nrow(imputed) == 140
save("bocf_replacements", imputed)
save("analytic_data_bocf", data)

display_rows = model_comparison[model_comparison.model .== "С полом", :]
p = plot(yticks=(1:2,["Наблюдаемые оценки (n=560)","Перенос исходной оценки (n=700)"]),
    xlabel="Скорректированная разность NIHSS: препарат минус плацебо",
    ylims=(0.4,2.6), xlims=(-3.2,0.4), legend=false, size=(1250,600), left_margin=12Plots.mm)
for i in 1:2
    r=display_rows[i,:]
    scatter!(p,[r.effect],[i];xerror=([r.effect-r.ci_low],[r.ci_high-r.effect]),
        color=colors[i],markersize=7,linewidth=2)
end
vline!(p,[0];color=:black,linestyle=:dash)
savefig(p,joinpath(fig,"ancova_scenarios.png"))
println("ANCOVA и сценарий BOCF рассчитаны; исходные оценки не перезаписаны.")
show(stdout,MIME("text/plain"),model_comparison)
