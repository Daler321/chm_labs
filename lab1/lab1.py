#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная работа 1.
Число обусловленности и чувствительность на дискретной модели:
число решений сравнения a^y ≡ c (mod b).

Запуск:  python3 lab1.py            (полный прогон, ~1-2 минуты)
         python3 lab1.py --quick    (без самых долгих замеров)

Результаты (таблицы, графики, results.json) пишутся в папку out/.
Используются только стандартная библиотека Python и Matplotlib (только для графиков).
"""
import json
import math
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
QUICK = "--quick" in sys.argv

# =====================================================================
# 1. Три реализации N(a, b, c) = #{ y in 0..b-1 : a^y ≡ c (mod b) }
#    Соглашения: b >= 2, a, c in 0..b-1, 0^0 = 1.
# =====================================================================


def count_naive(a: int, b: int, c: int) -> int:
    """Для каждого y отдельно считаем a^y mod b через y умножений. O(b^2)."""
    c %= b  # сравниваем ОСТАТКИ: a^y mod b == c mod b
    cnt = 0
    for y in range(b):
        r = 1 % b  # a^0 = 1 (в том числе 0^0 = 1)
        for _ in range(y):
            r = (r * a) % b
        if r == c:
            cnt += 1
    return cnt


def count_fastpow(a: int, b: int, c: int) -> int:
    """Для каждого y — быстрое (двоичное) возведение в степень. O(b log b).
    pow(a, y, b) в Python — это C-реализация двоичного возведения;
    pow(0, 0, b) = 1 при b >= 2, т.е. соглашение 0^0 = 1 выполнено."""
    c %= b  # сравниваем ОСТАТКИ: a^y mod b == c mod b
    cnt = 0
    for y in range(b):
        if pow(a, y, b) == c:
            cnt += 1
    return cnt


def count_iter(a: int, b: int, c: int) -> int:
    """Один проход по y; следующий остаток = предыдущий * a mod b. O(b)."""
    c %= b  # сравниваем ОСТАТКИ: a^y mod b == c mod b
    cnt = int(c == 1)
    r = 1
    for _ in range(1, b):
        r = r * a % b
        cnt += r == c
    return cnt


# --- собственная реализация двоичного возведения (со счётчиком умножений) ---
def binpow_counted(a: int, y: int, b: int):
    """Возвращает (a^y mod b, число модульных умножений). 0^0 = 1."""
    result, base, mults = 1 % b, a % b, 0
    while y > 0:
        if y & 1:
            result = (result * base) % b
            mults += 1
        y >>= 1
        if y:
            base = (base * base) % b
            mults += 1
    return result, mults


def count_fastpow_own(a: int, b: int, c: int):
    """То же, что count_fastpow, но на собственном binary exponentiation.
    Возвращает (N, число модульных умножений)."""
    c %= b  # сравниваем ОСТАТКИ: a^y mod b == c mod b
    cnt, total = 0, 0
    for y in range(b):
        r, m = binpow_counted(a, y, b)
        total += m
        cnt += r == c
    return cnt, total


def mults_naive_full(b):  # sum_{y=0}^{b-1} y
    return b * (b - 1) // 2


def mults_iter_full(b):  # b-1 умножений между b соседними значениями y
    return b - 1


# =====================================================================
# 2. Разреженная модель  N_sp(a,b,c) = #{ y in Y(b) : a^y ≡ c (mod b) }
#    Y(b) = { floor(i (b-1)/(k-1)) : i = 0..k-1 },  k = 500
# =====================================================================
K = 500


def sparse_Y(b: int, k: int = K):
    """Множество Y(b) (отсортированный список БЕЗ повторов: при b < k
    значения floor(i(b-1)/(k-1)) повторяются, а Y — множество)."""
    return sorted({(i * (b - 1)) // (k - 1) for i in range(k)})


def count_sp_naive(a: int, b: int, c: int) -> int:
    c %= b  # сравниваем ОСТАТКИ: a^y mod b == c mod b
    cnt = 0
    for y in sparse_Y(b):
        r = 1 % b
        for _ in range(y):
            r = (r * a) % b
        if r == c:
            cnt += 1
    return cnt


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    c %= b  # сравниваем ОСТАТКИ: a^y mod b == c mod b
    cnt = 0
    for y in sparse_Y(b):
        if pow(a, y, b) == c:
            cnt += 1
    return cnt


def count_sp_iter(a: int, b: int, c: int) -> int:
    """Сканируем ВЕСЬ диапазон 0..b-1 с инкрементальным пересчётом a^y mod b
    и проверяем y in Y(b) (указатель по отсортированному Y — O(1) на шаг)."""
    c %= b  # сравниваем ОСТАТКИ: a^y mod b == c mod b
    Y = sparse_Y(b)
    j = 1  # y = 0 уже проверен, последний элемент Y равен b-1
    cnt = int(c == 1)
    r = 1
    for y in range(1, b):
        r = r * a % b
        if y == Y[j]:
            if r == c:
                cnt += 1
            j += 1
    return cnt


# =====================================================================
# 3. Чувствительность и число обусловленности
# =====================================================================


def perturbations(a, b, c):
    """U(p): один параметр на ±1 (по модулю b для a, c; b'>=2 для b)."""
    U = [
        ((a + 1) % b, b, c, "a+1"),
        ((a - 1) % b, b, c, "a-1"),
        (a, b, (c + 1) % b, "c+1"),
        (a, b, (c - 1) % b, "c-1"),
    ]
    for db in (+1, -1):
        b2 = b + db
        if b2 >= 2:
            U.append((a % b2, b2, c % b2, "b%+d" % db))
    return U


def sensitivity(Nf, p, p2):
    """S(p, p'-p) = (|N(p')-N(p)| / max(N(p),1)) / max_i(|Δp_i|/max(|p_i|,1)).
    Возвращает None, если знаменатель = 0 (возмущение пропускается)."""
    dp = [abs(x2 - x) / max(abs(x), 1) for x, x2 in zip(p, p2)]
    den = max(dp)
    if den == 0:
        return None
    n, n2 = Nf(*p), Nf(*p2)
    return (abs(n2 - n) / max(n, 1)) / den


def kappa_lab(Nf, a, b, c):
    """κ_lab(p) = max_{p' in U(p)} S(p, p'-p); 0, если N не меняется нигде."""
    best, arg = 0.0, None
    for a2, b2, c2, name in perturbations(a, b, c):
        s = sensitivity(Nf, (a, b, c), (a2, b2, c2))
        if s is not None and s > best:
            best, arg = s, name
    return best, arg


# =====================================================================
# Вспомогательное: тайминг
# =====================================================================


def timeit(f, *args, repeat=1):
    best = float("inf")
    val = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        val = f(*args)
        best = min(best, time.perf_counter() - t0)
    return best, val


def table_N(bmax):
    """tab[b][a][c] = N(a,b,c) для всех b = 2..bmax (быстро, одним проходом по y)."""
    tab = {}
    for b in range(2, bmax + 1):
        T = [[0] * b for _ in range(b)]
        for a in range(b):
            r = 1 % b
            for _ in range(b):
                T[a][r] += 1
                r = (r * a) % b
        tab[b] = T
    return tab


def main():
    R = {}  # сюда собираем результаты для отчёта

    # =====================================================================
    # Эксперимент A: корректность, проверочная таблица (разд. 4, 6.1)
    # =====================================================================
    check_rows = [(2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 1), (0, 7, 0, 1), (0, 7, 1, 1)]
    R["check"] = []
    for a, b, c, expected in check_rows:
        r = dict(
            a=a,
            b=b,
            c=c,
            expected=expected,
            naive=count_naive(a, b, c),
            fastpow=count_fastpow(a, b, c),
            iter=count_iter(a, b, c),
        )
        r["ys"] = [y for y in range(b) if pow(a, y, b) == c]
        R["check"].append(r)
        assert r["naive"] == r["fastpow"] == r["iter"]

    # c >= b тоже допустимо: сравнение по модулю b, т.е. остаток a^y mod b сравнивается с c mod b
    assert count_naive(2, 7, 11) == count_fastpow(2, 7, 11) == count_iter(2, 7, 11) == 2
    assert (
        count_sp_naive(2, 1000, 1001)
        == count_sp_fastpow(2, 1000, 1001)
        == count_sp_iter(2, 1000, 1001)
        == count_sp_fastpow(2, 1000, 1)
    )

    # Полная проверка совпадения трёх реализаций на всех (a, b, c), b <= 40
    n_checked = 0
    for b in range(2, 41):
        for a in range(b):
            for c in range(b):
                v = count_naive(a, b, c)
                assert v == count_fastpow(a, b, c) == count_iter(a, b, c)
                n_checked += 1
    R["n_checked_all3"] = n_checked

    # Совпадение числа умножений с формулами (собственный binary exponentiation)
    R["mult_counts"] = []
    for b in (10, 100, 1000):
        N_own, mu = count_fastpow_own(2, b, 1)
        assert N_own == count_iter(2, b, 1)
        R["mult_counts"].append(
            dict(
                b=b,
                naive=mults_naive_full(b),
                fastpow=mu,
                iter=mults_iter_full(b),
                bLogb=round(b * math.log2(b)),
            )
        )

    # =====================================================================
    # Эксперимент B: замеры времени, полный диапазон (разд. 6.2)
    # =====================================================================
    bs = [100, 300, 1000, 3000, 10000]
    if QUICK:
        bs = [100, 300, 1000, 3000]
    times = {"naive": [], "fastpow": [], "iter": []}
    for b in bs:
        for name, f in (
            ("naive", count_naive),
            ("fastpow", count_fastpow),
            ("iter", count_iter),
        ):
            rep = 5 if (name != "naive" or b <= 1000) else 1
            t, v = timeit(f, 2, b, 1, repeat=rep)  # берём минимум из повторов
            times[name].append(t)
        print("full b=%d" % b, {k: round(v[-1], 5) for k, v in times.items()}, flush=True)
    slopes = {}
    for name in times:
        # наклон МНК по логарифмам: s = cov(ln b, ln t) / var(ln b)  (без внешних библиотек)
        x = [math.log(v) for v in bs]
        y = [math.log(v) for v in times[name]]
        mx, my = sum(x) / len(x), sum(y) / len(y)
        slopes[name] = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum(
            (a - mx) ** 2 for a in x
        )
    # наклон ещё и по двум последним точкам (там меньше влияние накладных расходов)
    slopes_tail = {}
    for name in times:
        t = times[name]
        slopes_tail[name] = math.log(t[-1] / t[-2]) / math.log(bs[-1] / bs[-2])
    R["time_full"] = dict(bs=bs, times=times, slopes=slopes, slopes_tail=slopes_tail)
    tN, tI = times["naive"][-1], times["iter"][-1]
    R["time_full"]["ratio_naive_iter_last"] = tN / tI
    R["time_full"]["ratio_naive_fastpow_last"] = tN / times["fastpow"][-1]
    # экстраполяция count_naive на b = 1e5: t ∝ b^2
    R["time_full"]["naive_extrap_1e5"] = tN * (1e5 / bs[-1]) ** 2

    plt.figure(figsize=(6.4, 4.4))
    for name, mk in (("naive", "o-"), ("fastpow", "s-"), ("iter", "^-")):
        plt.loglog(bs, times[name], mk, label="count_" + name)
    bb = [float(v) for v in bs]
    plt.loglog(
        bb,
        [times["naive"][0] * (v / bb[0]) ** 2 for v in bb],
        "k:",
        lw=0.8,
        label="наклон 2",
    )
    plt.loglog(
        bb, [times["iter"][0] * (v / bb[0]) for v in bb], "k--", lw=0.8, label="наклон 1"
    )
    plt.xlabel("b")
    plt.ylabel("время, с")
    plt.grid(True, which="both", alpha=0.3)
    plt.title("Полный диапазон, a=2, c=1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "time_full.png"), dpi=170)
    plt.close()

    # =====================================================================
    # Эксперимент C: чувствительность (разд. 7)
    # =====================================================================
    tab = table_N(52)  # b до 52 (нужны b+1 при b<=50 и запас)


    def Nfast(a, b, c):
        return tab[b][a][c] if b in tab else count_iter(a, b, c)


    # --- Задание 1: N(a,b,c) и N(a,b,(c+1) mod b) ---
    rows1, jumps = [], []
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                n, n1 = Nfast(a, b, c), Nfast(a, b, (c + 1) % b)
                rows1.append((a, b, c, n, n1))
                if n != n1:
                    jumps.append((a, b, c, n, n1))
    R["task1_rows"] = rows1
    R["task1_jumps"] = jumps
    R["task1_vectors"] = {
        "%d,%d" % (a, b): [Nfast(a, b, c) for c in range(b)]
        for b in (7, 11, 13, 17)
        for a in (2, 3, 5)
    }
    # --- Задание 2: сводка по возмущениям a±1, b±1, c±1 ---
    agg = {}  # (kind) -> [число точек, число с ΔN≠0, сумма|ΔN|, max|ΔN|]
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                n = Nfast(a, b, c)
                for a2, b2, c2, name in perturbations(a, b, c):
                    kind = name[0] + ("±1")
                    d = abs(Nfast(a2, b2, c2) - n)
                    A = agg.setdefault(kind, [0, 0, 0, 0])
                    A[0] += 1
                    A[1] += d != 0
                    A[2] += d
                    A[3] = max(A[3], d)
    with open(os.path.join(OUT, "perturbations.csv"), "w") as f:
        f.write("a,b,c,N,a+1,a-1,c+1,c-1,b+1,b-1\n")
        for a, b, c, n, _ in rows1:
            neighbors = [Nfast(i, j, k) for i, j, k, _ in perturbations(a, b, c)]
            f.write(",".join(map(str, (a, b, c, n, *neighbors))) + "\n")
    R["task2_agg"] = {
        k: dict(
            points=v[0], changed=v[1], frac=v[1] / v[0], mean_abs=v[2] / v[0], max_abs=v[3]
        )
        for k, v in agg.items()
    }
    # примеры для b
    ex = []
    for a, b, c in [(2, 7, 4), (2, 11, 1), (3, 13, 1), (5, 17, 1), (2, 17, 1)]:
        n = Nfast(a, b, c)
        ex.append(
            dict(
                a=a,
                b=b,
                c=c,
                N=n,
                **{name: Nfast(a2, b2, c2) for a2, b2, c2, name in perturbations(a, b, c)}
            )
        )
    R["task2_examples"] = ex

    # --- Задание 3: κ_lab в 10 точках ---
    pts3 = [
        (2, 7, 4),
        (2, 7, 3),
        (3, 11, 1),
        (0, 7, 0),
        (0, 7, 1),
        (2, 11, 1),
        (5, 13, 8),
        (3, 13, 1),
        (2, 17, 1),
        (5, 17, 0),
    ]
    R["task3"] = []
    for p in pts3:
        k, arg = kappa_lab(Nfast, *p)
        R["task3"].append(dict(a=p[0], b=p[1], c=p[2], N=Nfast(*p), kappa=k, arg=arg))

    # --- Задание 4: N=0, но после ±1 N>0 ---
    cand = []
    for a, b, c in [(2, 7, 3), (2, 7, 5), (3, 7, 0), (2, 11, 0), (5, 13, 0), (2, 17, 2)]:
        if Nfast(a, b, c) != 0:
            continue
        for a2, b2, c2, name in perturbations(a, b, c):
            n2 = Nfast(a2, b2, c2)
            if n2 > 0:
                s = sensitivity(Nfast, (a, b, c), (a2, b2, c2))
                dp = max(
                    abs(x2 - x) / max(abs(x), 1) for x, x2 in zip((a, b, c), (a2, b2, c2))
                )
                cand.append(
                    dict(
                        p=(a, b, c), p2=(a2, b2, c2), pert=name, N=0, N2=n2, S_reg=s, den=dp
                    )
                )
                break
    R["task4"] = cand

    # --- Задание 5: мини-исследование b <= 50 ---
    zero = ge2 = total = 0
    hist = {}
    frac_b = {}
    kmax, kmax_pts = -1.0, []
    stable_examples = []
    hist_pert = {}
    for b in range(2, 51):
        changed = 0
        ch_kind = {"a": 0, "b": 0, "c": 0}
        for a in range(b):
            for c in range(b):
                n = Nfast(a, b, c)
                total += 1
                zero += n == 0
                ge2 += n >= 2
                hist[n] = hist.get(n, 0) + 1
                k, arg = kappa_lab(Nfast, a, b, c)
                changed += k > 0
                if k > kmax + 1e-12:
                    kmax, kmax_pts = k, [(a, b, c, n, arg)]
                elif abs(k - kmax) <= 1e-12:
                    kmax_pts.append((a, b, c, n, arg))
                if k == 0 and len(stable_examples) < 6 and b in (7, 11, 13) and a >= 2:
                    stable_examples.append((a, b, c, n))
                seen = set()
                for a2, b2, c2, name in perturbations(a, b, c):
                    if Nfast(a2, b2, c2) != n:
                        seen.add(name[0])
                for kk in seen:
                    ch_kind[kk] += 1
        frac_b[b] = dict(any=changed / b**2, **{kk: v / b**2 for kk, v in ch_kind.items()})
    R["task5"] = dict(
        total=total,
        zero=zero,
        ge2=ge2,
        hist=hist,
        kmax=kmax,
        kmax_pts=kmax_pts[:12],
        n_kmax=len(kmax_pts),
        stable_examples=stable_examples,
        frac_b=frac_b,
    )
    # для k=0: общее количество устойчивых точек
    n_stable = 0
    for b in range(2, 51):
        for a in range(b):
            for c in range(b):
                n_stable += kappa_lab(Nfast, a, b, c)[0] == 0
    R["task5"]["n_stable"] = n_stable
    print("task5", total, zero, ge2, kmax, kmax_pts[:3], n_stable, flush=True)

    # графики задания 5
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ks = sorted(hist)
    ax.bar(ks, [hist[k] for k in ks], color="#4c78a8")
    ax.set_yscale("log")
    ax.set_xlabel("N(a,b,c)")
    ax.set_ylabel("число точек (лог. шкала)")
    ax.set_title("Распределение N по всем (a,b,c), 2 ≤ b ≤ 50")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "hist_N.png"), dpi=170)
    plt.close()

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bsx = list(range(2, 51))
    ax.plot(
        bsx,
        [frac_b[b]["any"] for b in bsx],
        "o-",
        ms=3,
        label="хотя бы одно из 6 возмущений",
    )
    ax.plot(bsx, [frac_b[b]["c"] for b in bsx], "--", label="c ± 1")
    ax.plot(bsx, [frac_b[b]["a"] for b in bsx], "--", label="a ± 1")
    ax.plot(bsx, [frac_b[b]["b"] for b in bsx], "--", label="b ± 1")
    ax.set_xlabel("b")
    ax.set_ylabel("доля точек с ΔN ≠ 0")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("Доля точек, где N меняется")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "frac_changed.png"), dpi=170)
    plt.close()

    # =====================================================================
    # Эксперимент D: разреженная модель (разд. 8)
    # =====================================================================
    # --- 8.3.1 совпадение трёх реализаций ---
    import random

    rnd = random.Random(12345)
    sp_checks = []
    for b in [2, 5, 100, 499, 500, 501, 997, 1000, 4096, 10000, 30031, 65537, 100000]:
        ncombo = 6 if b <= 5000 else 2
        combos = [(1, 1 % b), (2, 1 % b), (0, 0)] if b > 5000 else []
        combos = combos[:ncombo]
        while len(combos) < ncombo:
            combos.append((rnd.randrange(b), rnd.randrange(b)))
        for a, c in combos:
            v1, v2, v3 = (
                count_sp_naive(a, b, c),
                count_sp_fastpow(a, b, c),
                count_sp_iter(a, b, c),
            )
            assert v1 == v2 == v3, (a, b, c, v1, v2, v3)
            sp_checks.append((a, b, c, v1, v2, v3, len(sparse_Y(b))))
    R["sp_checks"] = sp_checks
    print("sparse checks ok:", len(sp_checks), flush=True)

    # --- 8.3.2 таблица времени ---
    bl = [10**3, 10**5, 10**7, 10**9, 10**12, 10**15]
    LIMIT = 60.0
    sp_time = {n: [] for n in ("naive", "fastpow", "iter")}
    funcs = {"naive": count_sp_naive, "fastpow": count_sp_fastpow, "iter": count_sp_iter}
    # модели трудоёмкости для экстраполяции: операций на единицу
    last = {}  # name -> (b, t) последний фактический замер
    for b in bl:
        for name, f in funcs.items():
            # предсказание по последнему замеру (линейно по b для naive и iter)
            if name in last:
                b0, t0 = last[name]
                pred = (
                    t0 * (b / b0)
                    if name in ("naive", "iter")
                    else t0 * math.log(b) / math.log(b0)
                )
            else:
                pred = 0
            skip_quick = QUICK and b >= 10**7 and name != "fastpow"
            if pred > LIMIT or skip_quick:
                sp_time[name].append(dict(b=b, t=None, est=pred))
            else:
                t, _ = timeit(f, 2, b, 1)
                last[name] = (b, t)
                sp_time[name].append(dict(b=b, t=t, est=None))
        print("sparse b=%g" % b, {n: sp_time[n][-1] for n in sp_time}, flush=True)
    R["sp_time"] = sp_time

    plt.figure(figsize=(6.4, 4.4))
    for name, mk in (("naive", "o"), ("fastpow", "s"), ("iter", "^")):
        xs = [d["b"] for d in sp_time[name] if d["t"] is not None]
        ys = [d["t"] for d in sp_time[name] if d["t"] is not None]
        xe = [d["b"] for d in sp_time[name] if d["t"] is None]
        ye = [d["est"] for d in sp_time[name] if d["t"] is None]
        (line,) = plt.loglog(xs, ys, mk + "-", label="count_sp_" + name)
        if xe:
            plt.loglog(
                [xs[-1]] + xe, [ys[-1]] + ye, mk + ":", color=line.get_color(), mfc="none"
            )
    plt.axhline(LIMIT, color="gray", lw=0.8, ls="--")
    plt.text(1.5e10, LIMIT * 1.6, "лимит 60 с", fontsize=7)
    plt.text(1.5e10, 3e-3, "пустые маркеры —\nэкстраполяция", fontsize=7)
    plt.xlabel("b")
    plt.ylabel("время, с")
    plt.grid(True, which="both", alpha=0.3)
    plt.title("Разреженная модель, k = 500, a=2, c=1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "time_sparse.png"), dpi=170)
    plt.close()

    # --- 8.3.3 κ_lab для b in {1e6, 1e9, 1e12} (по быстрой реализации) ---
    R["sp_kappa"] = []
    for b in (10**6, 10**9, 10**12):
        pts = [(2, 1), (3, 1), (1, 1), (b - 1, 1), (5, 0), (7, 12345 % b)]
        for a, c in pts:
            k, arg = kappa_lab(count_sp_fastpow, a, b, c)
            R["sp_kappa"].append(
                dict(a=a, b=b, c=c, N=count_sp_fastpow(a, b, c), kappa=k, arg=arg)
            )
            print("kappa_sp", R["sp_kappa"][-1], flush=True)

    # --- 8.3.4 b = 1e12, c = 1: почему N_sp = 1 ---
    b12 = 10**12
    rng = random.Random(7)
    sample = [rng.randrange(b12) for _ in range(300)]
    cnt = {}
    for a in sample:
        v = count_sp_fastpow(a, b12, 1)
        cnt[v] = cnt.get(v, 0) + 1
    special = {
        a: count_sp_fastpow(a, b12, 1)
        for a in (0, 1, 2, 3, 7, 10, 999999, b12 - 1, b12 // 2 + 1, 10**6 + 1)
    }
    Y12 = sparse_Y(b12)
    R["sp_b12"] = dict(
        sample_distribution=cnt,
        special=special,
        Y0=Y12[0],
        Y1=Y12[1],
        Y_last=Y12[-1],
        gap=Y12[1] - Y12[0],
        lam=1024 * 5**11,
    )  # λ(10^12) = lcm(2^10, 4·5^11) = 2^10 · 5^11
    # число a, у которых N_sp(a,1e12,1)>1, среди первых/малых a: порядки
    small_hits = [a for a in range(0, 3000) if count_sp_fastpow(a, b12, 1) != 1]
    R["sp_b12"]["small_a_exceptions"] = small_hits[:20]
    # все решения x^2 ≡ 1 (mod 10^12) (элементы порядка ≤ 2) — для них N_sp > 1
    m2, m5 = 2**12, 5**12
    roots = set()
    for r2 in (1, m2 - 1, m2 // 2 - 1, m2 // 2 + 1):
        for r5 in (1, m5 - 1):
            # CRT
            x = (r2 * m5 * pow(m5, -1, m2) + r5 * m2 * pow(m2, -1, m5)) % b12
            assert (x * x) % b12 == 1
            roots.add(x)
    R["sp_b12"]["roots_of_one"] = {
        int(x): count_sp_fastpow(x, b12, 1) for x in sorted(roots)
    }
    print("b12:", R["sp_b12"], flush=True)

    # =====================================================================
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=str)
    print("DONE")


if __name__ == "__main__":
    main()
