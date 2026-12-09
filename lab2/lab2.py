#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная работа 2. «В поисках минимума: кто ищет, тот всегда найдёт».
Запуск экспериментов:  python3 lab2.py      (около 1 минуты)
Результаты: out/results.json, графики out/*.png.
Сами алгоритмы — в minimizers.py (реализованы самостоятельно; NumPy/Matplotlib/mpmath — только для
расчётов, графиков и проверки значений).
"""
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimizers import (grid_search, dichotomy, golden, fibonacci, brent, fib_numbers,
                        fib_index_for_eps, parabola_vertex, PHI)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

A_, B_ = -2.0, 2.0
C0, R0 = 0.37, 0.4
R = {}

# ------------------------------------------------------------------ функции из задания
FUNCS = {
    "f1": dict(f=lambda x: x, lo=-2.0, hi=-2.0, fstar=-2.0, tex="x"),
    "f2": dict(f=lambda x: -x, lo=2.0, hi=2.0, fstar=-2.0, tex="-x"),
    "f3": dict(f=lambda x: (x - C0) ** 2, lo=C0, hi=C0, fstar=0.0, tex="(x-c)^2"),
    "f4": dict(f=lambda x: abs(x - C0), lo=C0, hi=C0, fstar=0.0, tex="|x-c|"),
    "f5": dict(f=lambda x: (x - C0) ** 4, lo=C0, hi=C0, fstar=0.0, tex="(x-c)^4"),
    "f6": dict(f=lambda x: max(abs(x - C0) - R0, 0.0) ** 2, lo=C0 - R0, hi=C0 + R0, fstar=0.0,
               tex=r"\max\{|x-c|-r,0\}^2"),
    "f0": dict(f=lambda x: 1.0, lo=-2.0, hi=2.0, fstar=1.0, tex="1"),
    "fb": dict(f=lambda x: (x - 2.0) ** 2, lo=2.0, hi=2.0, fstar=0.0, tex="(x-2)^2"),
}
METHODS = ["grid", "dichotomy", "golden", "fibonacci"]


def Ex_of(x, spec):
    if x is None:
        return None
    return max(spec["lo"] - x, 0.0, x - spec["hi"])


def Ef_of(x, spec):
    if x is None:
        return None
    return spec["f"](x) - spec["fstar"]


def run(fname, method, eps=None, N=None, a=A_, b=B_):
    spec = FUNCS[fname]
    f = spec["f"]
    kw = dict(eps=eps, budget=N)
    if method == "grid":
        res = grid_search(f, a, b, **kw)
    elif method == "dichotomy":
        res = dichotomy(f, a, b, **kw)
    elif method == "golden":
        res = golden(f, a, b, **kw)
    elif method == "fibonacci":
        res = fibonacci(f, a, b, **kw)
    elif method == "brent":
        res = brent(f, a, b, eps)
    else:
        raise ValueError(method)
    row = dict(func=fname, method=method, eps=eps, N=N, Nf=res["Nf"], L=res["L"], x=res["x"],
               Ex=Ex_of(res["x"], spec), Ef=Ef_of(res["x"], spec), reason=res["reason"],
               iters=res["iters"], exceeded=res.get("exceeded", False),
               n_theory=res.get("n_theory"), a=res["a"], b=res["b"])
    if res["x"] is not None:
        # проверка: итоговый интервал содержит точку из X*
        row["contains_X"] = (res["a"] <= spec["hi"] + 1e-12) and (res["b"] >= spec["lo"] - 1e-12)
        if N is not None:
            assert res["Nf"] <= N, (fname, method, N, res["Nf"])
    if res["x"] is not None:
        assert res["x"] == (res["a"] + res["b"]) / 2
        assert row["contains_X"]
        assert res["Nf"] == len(res["points"]) == len({p[0] for p in res["points"]})
        if res["reason"] == "tolerance":
            assert res["L"] <= 2 * eps
    return row, res


# =====================================================================================
# Задание 1 (численная часть): малое E_f не означает малое E_x
# =====================================================================================
R["t1_example"] = []
for dx in (0.1, 0.01, 0.001):
    R["t1_example"].append(dict(dx=dx, Ef2=dx ** 2, Ef4=dx ** 4))

# =====================================================================================
# Задание 3: как изменяется промежуток неопределённости (f = (x-0.37)^2 на [-2,2])
# =====================================================================================
f3 = FUNCS["f3"]["f"]
t3 = {}
r_d1 = dichotomy(f3, A_, B_, delta=1e-3, max_iters=25)
r_d2 = dichotomy(f3, A_, B_, delta=1e-6, max_iters=25)
r_g = golden(f3, A_, B_, max_iters=80)                       # до остановки по округлению
r_f = fibonacci(f3, A_, B_, budget=42)                       # n = 40


def ratios(Ls):
    return [Ls[i + 1] / Ls[i] for i in range(len(Ls) - 1)]


t3["dich_d1e-3"] = dict(Ls=r_d1["Ls"], r=ratios(r_d1["Ls"]), reason=r_d1["reason"])
t3["dich_d1e-6"] = dict(Ls=r_d2["Ls"], r=ratios(r_d2["Ls"]), reason=r_d2["reason"])
t3["golden"] = dict(Ls=r_g["Ls"], r=ratios(r_g["Ls"]), reason=r_g["reason"], iters=r_g["iters"])
t3["fib"] = dict(Ls=r_f["Ls"], r=ratios(r_f["Ls"]), n=r_f["n_fib"], delta=r_f["delta"])
F = fib_numbers(45)
n_f = r_f["n_fib"]
t3["fib"]["theory_r"] = [F[n_f - k - 1] / F[n_f - k] for k in range(0, n_f - 3)]
t3["golden_phi"] = PHI
t3["fib_ratio_limit_check"] = [F[m - 1] / F[m] for m in (5, 10, 20, 30, 40)]
R["task3"] = t3

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ks = range(len(r_d1["Ls"]))
ax[0].semilogy(range(len(r_d1["Ls"])), r_d1["Ls"], "o-", ms=3, label="дихотомия δ=1e-3")
ax[0].semilogy(range(len(r_d2["Ls"])), r_d2["Ls"], "s-", ms=3, label="дихотомия δ=1e-6")
ax[0].semilogy(range(len(r_g["Ls"])), r_g["Ls"], "^-", ms=3, label="золотое сечение")
ax[0].semilogy(range(len(r_f["Ls"])), r_f["Ls"], "d-", ms=3, label="Фибоначчи (n=40)")
ax[0].set_xlabel("номер итерации k"); ax[0].set_ylabel("$L_k$"); ax[0].grid(True, alpha=.3)
ax[0].legend(); ax[0].set_title("Длина интервала неопределённости")
for nm, Ls, mk in (("дихотомия δ=1e-3", r_d1["Ls"], "o-"), ("дихотомия δ=1e-6", r_d2["Ls"], "s-"),
                   ("золотое сечение", r_g["Ls"], "^-"), ("Фибоначчи (n=40)", r_f["Ls"], "d-")):
    rr = ratios(Ls)
    ax[1].plot(range(1, len(rr) + 1), rr, mk, ms=3, label=nm)
ax[1].axhline(PHI, color="gray", ls=":", lw=.8); ax[1].axhline(.5, color="gray", ls=":", lw=.8)
ax[1].set_xlabel("номер итерации k"); ax[1].set_ylabel("$r_k=L_{k}/L_{k-1}$"); ax[1].set_ylim(0, 1.05)
ax[1].grid(True, alpha=.3); ax[1].legend(fontsize=7); ax[1].set_title("Коэффициент сокращения")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_task3.png")); plt.close()

# =====================================================================================
# Задание 4
# =====================================================================================
rows_tol, rows_budget, rows_extra = [], [], []
bad = []
for fn in ("f1", "f2", "f3", "f4", "f5", "f6"):
    for eps in (1e-2, 1e-4, 1e-6):
        for m in METHODS:
            row, res = run(fn, m, eps=eps)
            rows_tol.append(row)
            if row.get("contains_X") is False:
                bad.append(row)
            if res["x"] is not None and res["reason"] == "tolerance":
                assert res["L"] <= 2 * eps, (fn, m, eps, res["L"])
for fn in ("f0", "fb"):
    for m in METHODS:
        row, _ = run(fn, m, eps=1e-4)
        rows_extra.append(row)
for fn in ("f3", "f6"):
    for N in (10, 20, 40):
        for m in METHODS:
            row, _ = run(fn, m, N=N)
            rows_budget.append(row)
            if row.get("contains_X") is False:
                bad.append(row)
assert not bad
R["t4_tol"] = rows_tol
R["t4_budget"] = rows_budget
R["t4_extra"] = rows_extra
R["t4_bad"] = bad
print("rows without X* in final interval:", len(bad))

# теоретические оценки числа вычислений (задание 3 -> 4.4)
L0 = B_ - A_


def theory_nf(method, eps):
    if method == "grid":
        return math.ceil(L0 / eps) + 1
    if method == "dichotomy":
        k = math.ceil(math.log2((L0 - eps) / eps))
        return 2 * k + 3
    if method == "golden":
        n = math.ceil(math.log(2 * eps / L0) / math.log(PHI))
        return n + 4
    if method == "fibonacci":
        return fib_index_for_eps(L0, eps) + 2


eps_list = [10.0 ** (-p) for p in np.arange(1, 9.01, 0.5)]
nf_curve = {m: [] for m in METHODS}
nf_theory = {m: [] for m in METHODS}
for e in eps_list:
    for m in METHODS:
        nf_theory[m].append(theory_nf(m, e))
        row, res = run("f3", m, eps=e)
        nf_curve[m].append(row["Nf"])
R["nf_curve"] = dict(eps=eps_list, exp=nf_curve, theory=nf_theory)
R["nf_theory_vs_exp"] = []
for e in (1e-2, 1e-4, 1e-6):
    d = dict(eps=e)
    for m in METHODS:
        i = eps_list.index(min(eps_list, key=lambda t: abs(math.log10(t) - math.log10(e))))
        d[m + "_th"] = theory_nf(m, e)
        row, res = run("f3", m, eps=e)
        d[m + "_exp"] = row["Nf"]
    R["nf_theory_vs_exp"].append(d)

plt.figure(figsize=(6.4, 4.4))
for m, mk in zip(METHODS, ("o", "s", "^", "d")):
    xs = [e for e, v in zip(eps_list, nf_curve[m]) if v is not None]
    ys = [v for v in nf_curve[m] if v is not None]
    ln, = plt.loglog(xs, ys, mk + "-", ms=3, label=m)
    plt.loglog(eps_list, nf_theory[m], "--", color=ln.get_color(), lw=.8)
plt.axhline(1e5, color="gray", lw=.8, ls=":")
plt.text(1.5e-8, 1.3e5, "лимит сетки 1e5", fontsize=7)
plt.xlabel("$\\varepsilon_x$"); plt.ylabel("$N_f$"); plt.grid(True, which="both", alpha=.3)
plt.title("Число вычислений от требуемой точности ($f_3$)\nсплошные — эксперимент, пунктир — теория")
plt.legend(); plt.gca().invert_xaxis()
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_nf_eps.png")); plt.close()

# итоговая длина и ошибки от затрат (бюджет), f3
Ns = list(range(6, 61, 2))
cost = {m: dict(N=[], Nf=[], L=[], Ex=[], Ef=[]) for m in METHODS}
for N in Ns:
    for m in METHODS:
        row, res = run("f3", m, N=N)
        c = cost[m]
        c["N"].append(N); c["Nf"].append(row["Nf"]); c["L"].append(row["L"])
        c["Ex"].append(row["Ex"]); c["Ef"].append(row["Ef"])
R["cost_f3"] = cost
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
for m, mk in zip(METHODS, ("o", "s", "^", "d")):
    c = cost[m]
    ax[0].semilogy(c["Nf"], c["L"], mk + "-", ms=3, label=m)
    ax[1].semilogy(c["Nf"], [max(v, 1e-17) for v in c["Ex"]], mk + "-", ms=3, label=m)
    ax[2].semilogy(c["Nf"], [max(v, 1e-34) for v in c["Ef"]], mk + "-", ms=3, label=m)
for a_, t in zip(ax, ("Длина интервала $L$", "Ошибка по аргументу $E_x$", "Ошибка по функции $E_f$")):
    a_.set_xlabel("$N_f$"); a_.set_title(t); a_.grid(True, which="both", alpha=.3)
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_budget.png")); plt.close()

# =====================================================================================
# Задание 5: без унимодальности
# =====================================================================================
def g(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


t5 = {}
xx = np.linspace(-2, 2, 1601)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(xx, [g(x) for x in xx], "k")
ax[0].plot([-0.8, 1.2], [0.15, 0], "ro")
ax[0].annotate("локальный min\n(−0,8; 0,15)", (-0.8, 0.15), (-1.9, 1.5), arrowprops=dict(arrowstyle="->"))
ax[0].annotate("глобальный min\n(1,2; 0)", (1.2, 0), (1.3, 1.5), arrowprops=dict(arrowstyle="->"))
for axis in ax:
    axis.set_xlabel("x")
    axis.set_ylabel("g(x)")
ax[0].set_title("g(x) на [−2, 2]: две долины"); ax[0].grid(alpha=.3)
x2 = np.linspace(.5, 2, 400)
ax[1].plot(x2, [g(x) for x in x2], "k"); ax[1].plot([1.2], [0], "ro")
ax[1].set_title("g(x) на [0,5; 2]: унимодальна"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_g.png")); plt.close()

GSPEC = dict(f=g, lo=1.2, hi=1.2, fstar=0.0)
t5["rows"] = []
hist_runs = {}
for (aa, bb) in ((-2.0, 2.0), (0.5, 2.0)):
    for m in METHODS:
        kw = dict(eps=1e-4)
        if m == "grid":
            res = grid_search(g, aa, bb, **kw)
        elif m == "dichotomy":
            res = dichotomy(g, aa, bb, **kw)
        elif m == "golden":
            res = golden(g, aa, bb, **kw)
        else:
            res = fibonacci(g, aa, bb, **kw)
        row = dict(seg=[aa, bb], method=m, Nf=res["Nf"], L=res["L"], x=res["x"], Ex=Ex_of(res["x"], GSPEC),
                   Ef=Ef_of(res["x"], GSPEC), reason=res["reason"], a=res["a"], b=res["b"])
        # первое исключение глобального минимума
        if m != "grid":
            ints = [(h["a"], h["b"]) for h in res["history"]] + [(res["a"], res["b"])]
            first = None
            for j in range(len(ints) - 1):
                if ints[j][0] <= 1.2 <= ints[j][1] and not (ints[j + 1][0] <= 1.2 <= ints[j + 1][1]):
                    h = res["history"][j]
                    first = dict(step=j + 1, a=h["a"], b=h["b"], c=h["c"], d=h["d"], fc=h["fc"], fd=h["fd"],
                                 new=list(ints[j + 1]), kept="[a,d]" if h["fc"] <= h["fd"] else "[c,b]")
                    break
            row["first_excl"] = first
            hist_runs[(aa, m)] = ints
        t5["rows"].append(row)
R["task5"] = t5
print("g rows:", [(r["seg"], r["method"], round(r["x"], 4), r["reason"]) for r in t5["rows"]])

fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
for a_, m in zip(ax, ("dichotomy", "golden", "fibonacci")):
    ints = hist_runs[(-2.0, m)]
    for j, (lo, hi) in enumerate(ints[:14]):
        a_.plot([lo, hi], [j, j], "b-", lw=3, solid_capstyle="butt")
    a_.axvline(1.2, color="g", ls="--", label="глобальный min 1,2")
    a_.axvline(-0.8, color="r", ls=":", label="локальный min −0,8")
    a_.invert_yaxis(); a_.set_title(m); a_.set_xlabel("x"); a_.set_ylabel("шаг k"); a_.grid(alpha=.3)
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_g_hist.png")); plt.close()

# «совпадение в отдельном запуске»: правая граница B пробегает диапазон
Bs = np.linspace(1.3, 4.0, 271)
succ = {m: [] for m in ("dichotomy", "golden", "fibonacci")}
for Bv in Bs:
    for m, fn in (("dichotomy", dichotomy), ("golden", golden), ("fibonacci", fibonacci)):
        res = fn(g, -2.0, float(Bv), eps=1e-4)
        succ[m].append(1 if abs(res["x"] - 1.2) < 1e-2 else 0)
t5["scan"] = dict(B=list(map(float, Bs)), succ=succ,
                  frac={m: sum(v) / len(v) for m, v in succ.items()})
fig, ax = plt.subplots(figsize=(8, 2.8))
for i, m in enumerate(succ):
    ax.fill_between(Bs, i, i + np.array(succ[m]) * .8, step="mid", alpha=.8, label=m)
ax.set_yticks([.4, 1.4, 2.4]); ax.set_yticklabels(list(succ))
ax.set_xlabel("правая граница B отрезка [−2, B]"); ax.set_title("Нашёл ли метод глобальный минимум 1,2 (закрашено — да)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_g_scan.png")); plt.close()

# =====================================================================================
# Задание 6: масштабирование значений f -> A f + B
# =====================================================================================
import mpmath as mp
mp.mp.dps = 80
t6 = {"rows": []}
c_mp = mp.mpf(C0)           # ровно то же двоичное число, что и в double
for fn, pw in (("f3", 2), ("f5", 4)):
    spec = FUNCS[fn]
    # эталон: золотое сечение с ТОЧНЫМИ значениями f (80 знаков)
    fmp = lambda x, pw=pw: (mp.mpf(x) - c_mp) ** pw
    ref = golden(fmp, A_, B_, eps=1e-6)
    t6["ref_" + fn] = dict(x=ref["x"], a=ref["a"], b=ref["b"], Nf=ref["Nf"], iters=ref["iters"])
    for A in (1e-12, 1.0, 1e12):
        for Bv in (0.0, 1e16):
            ft = lambda x, A=A, Bv=Bv, spec=spec: A * spec["f"](x) + Bv
            res = golden(ft, A_, B_, eps=1e-6)
            # сравнения вдоль траектории double-запуска против точной арифметики
            Amp, Bmp = mp.mpf(A), mp.mpf(Bv)
            flips, first_flip = 0, None
            for h in res["history"]:
                ex_c = Amp * (mp.mpf(h["c"]) - c_mp) ** pw + Bmp
                ex_d = Amp * (mp.mpf(h["d"]) - c_mp) ** pw + Bmp
                if (h["fc"] <= h["fd"]) != (ex_c <= ex_d):
                    flips += 1
                    if first_flip is None:
                        first_flip = h["k"]
            x = res["x"]
            Ef_naive = (ft(x) - ft(C0)) / A                      # «как посчитал бы наивно»
            Ef_orig = spec["f"](x) - spec["fstar"]               # по исходной f
            t6["rows"].append(dict(func=fn, A=A, B=Bv, x=x, a=res["a"], b=res["b"], L=res["L"], Nf=res["Nf"],
                                   iters=res["iters"], reason=res["reason"], flips=flips, first_flip=first_flip,
                                   n_cmp=len(res["history"]), Ex=abs(x - C0), Ef_orig=Ef_orig,
                                   Ef_naive=Ef_naive, same_as_ref=(res["a"] == ref["a"] and res["b"] == ref["b"])))
# пример, когда различие значений теряется
t6["ulp_1e16"] = float(np.spacing(1e16))
t6["example_tie"] = dict(v1=1e16 + 1e-12 * 3.0, v2=1e16 + 1e-12 * 5.0, equal=(1e16 + 1e-12 * 3.0 == 1e16 + 1e-12 * 5.0))
R["task6"] = t6

# =====================================================================================
# Задание 7: метод Брента
# =====================================================================================
t7 = {"rows": []}
for fn in ("f3", "f4", "f5"):
    for eps in (1e-4, 1e-6):
        rb, rbres = run(fn, "brent", eps=eps)
        rg, rgres = run(fn, "golden", eps=eps)
        types = rbres["step_types"]
        cnt = {}
        for t in types:
            cnt[t] = cnt.get(t, 0) + 1
        t7["rows"].append(dict(func=fn, eps=eps, brent=rb, golden=rg, step_counts=cnt, types=types,
                               crit_L=rbres["L"], crit_ok_L=(rbres["L"] <= 2 * eps),
                               maxdist=max(rbres["best_x"] - rbres["a"], rbres["b"] - rbres["best_x"])))
# демонстрация вершины параболы (без производных): точки на y = (x-0.37)^2 + 1
v = parabola_vertex((-1.0, (-1 - C0) ** 2 + 1), (0.0, C0 ** 2 + 1), (2.0, (2 - C0) ** 2 + 1))
t7["vertex_demo"] = dict(t0=v[0], A=v[1])
v2 = parabola_vertex((0.0, 1.0), (1.0, 2.0), (2.0, 3.0))          # точки на прямой
t7["collinear_demo"] = dict(t0=v2[0], A=v2[1])
# Nf для Брента vs золотое сечение в широком диапазоне eps (график)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
epsl = [10.0 ** (-p) for p in np.arange(2, 9.01, 1.0)]
for fn, mk in (("f3", "o"), ("f4", "s"), ("f5", "^")):
    ax.semilogx(epsl, [run(fn, "brent", eps=e)[0]["Nf"] for e in epsl], mk + "-", ms=3, label="Брент " + fn)
    ax.semilogx(epsl, [run(fn, "golden", eps=e)[0]["Nf"] for e in epsl], mk + "--", ms=3, color="gray",
                label="золотое " + fn if fn == "f3" else None)
ax.set_xlabel("$\\varepsilon_x$"); ax.set_ylabel("$N_f$"); ax.grid(alpha=.3); ax.invert_xaxis(); ax.legend(fontsize=7)
ax.set_title("Брент и золотое сечение: $N_f$ от точности")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_brent.png")); plt.close()
R["task7"] = t7

# =====================================================================================
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if isinstance(o, mp.mpf):
        return float(o)
    return o


# История сравнения g на обоих отрезках: границы до шага, пробы и принятая граница.
with open(os.path.join(OUT, "g_history.json"), "w") as history_file:
    histories = []
    for aa, bb in ((-2.0, 2.0), (0.5, 2.0)):
        for solve in (dichotomy, golden, fibonacci):
            trace = solve(g, aa, bb, eps=1e-4)
            histories.append(dict(method=trace["method"], interval=[aa, bb],
                                  history=trace["history"], final=[trace["a"], trace["b"]]))
    json.dump(histories, history_file, indent=1)

with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(clean(R), fh, ensure_ascii=False, indent=1)
print("DONE")
