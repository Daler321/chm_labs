# -*- coding: utf-8 -*-
"""
Лабораторная работа 2. Поиск минимума унимодальной функции без производной.

Реализованы (самостоятельно, без SciPy):
  grid_search   — равномерный сеточный поиск
  dichotomy     — дихотомия
  golden        — золотое сечение
  fibonacci     — поиск Фибоначчи
  brent         — метод Брента (золотое сечение + параболическая интерполяция)

Общие соглашения (из задания):
  * текущий интервал неопределённости [a_k, b_k] содержит хотя бы одну точку из X*;
  * основной критерий остановки: L_k = b_k - a_k <= 2*eps_x; возвращается середина x = (a_k+b_k)/2;
  * Nf — число ФАКТИЧЕСКИХ вычислений функции; найденные значения кэшируются и повторно
    не считаются; сначала считаем f(a) и f(b), в конце — f(x), если оно ещё не известно;
    всё это входит в Nf и в бюджет;
  * для последовательных методов правило сокращения единое: при f(c) <= f(d) оставляем [a, d],
    иначе [c, b] (в том числе при равенстве);
  * о достижении точности сообщается (reason == 'tolerance') только если сработал критерий
    по длине интервала; остановка по бюджету / округлению / лимиту помечается отдельно.

Каждая функция возвращает словарь с ключами:
  method, x (найденная точка), fx, a, b (итоговый интервал), L, iters, Nf, reason,
  history (список шагов), Ls (длины интервала L_0, L_1, ...), points (порядок вычислений f).
"""
import math

PHI = (math.sqrt(5.0) - 1.0) / 2.0          # 0.6180339887... (коэффициент золотого сечения)
C_GOLD = (3.0 - math.sqrt(5.0)) / 2.0       # 0.3819660112... = 1 - PHI
MACH_EPS = 2.220446049250313e-16


# ---------------------------------------------------------------------------
class Evaluator:
    """Счётчик обращений к функции с кэшем.

    kind: 'end'  — f(a), f(b) (резерв на концах);
          'interior' — внутренние шаги метода;
          'final' — вычисление f в итоговой точке.
    interior_limit — максимум НОВЫХ внутренних вычислений (для режима бюджета N: N-3).
    """

    def __init__(self, f, interior_limit=None):
        self.f = f
        self.cache = {}
        self.nf = 0
        self.interior = 0
        self.limit = interior_limit
        self.points = []

    def get(self, x, kind="interior"):
        if x in self.cache:
            return self.cache[x]            # повторное использование — Nf не растёт
        v = self.f(x)
        self.cache[x] = v
        self.nf += 1
        if kind == "interior":
            self.interior += 1
        self.points.append((x, v, kind))
        return v

    def can_interior(self, k=1):
        return self.limit is None or self.interior + k <= self.limit


def _finish(ev, method, a, b, hist, Ls, iters, reason, xhat=None, **extra):
    """Общая концовка: итоговая точка — середина интервала, f(x) считаем, если неизвестно."""
    xh = 0.5 * (a + b) if xhat is None else xhat
    fx = ev.get(xh, "final")
    d = dict(method=method, x=xh, fx=fx, a=a, b=b, L=b - a, iters=iters, Nf=ev.nf,
             reason=reason, history=hist, Ls=Ls, points=list(ev.points),
             accuracy_reached=(reason == "tolerance"))
    d.update(extra)
    return d


def _new_eval(f, a, b, budget):
    ev = Evaluator(f, interior_limit=None if budget is None else budget - 3)
    ev.get(a, "end")
    ev.get(b, "end")
    return ev


# ---------------------------------------------------------------------------
# 1. Равномерный сеточный поиск
# ---------------------------------------------------------------------------
def grid_search(f, a, b, eps=None, budget=None, max_evals=100000):
    """Сетка из n узлов x_i = a + i*h, h = (b-a)/(n-1) (включая концы).
    Для унимодальной f минимум лежит в [x_{i-1}, x_{i+1}] вокруг узла с наименьшим значением
    (первого из равных), длина интервала <= 2h.
      * по точности:  2h <= 2*eps  =>  n = ceil((b-a)/eps) + 1;
      * по бюджету N: n = N - 1 (два конца + N-3 внутренних, один вызов резервируется на f(x)).
    Если нужно n > max_evals узлов, сетка НЕ огрубляется: возвращается пометка 'limit' и
    теоретическое число узлов."""
    L0 = b - a
    if budget is not None:
        n = budget - 1
        reason = "budget"
    else:
        n = int(math.ceil(L0 / eps)) + 1
        reason = "tolerance"
    if n > max_evals:
        return dict(method="grid", exceeded=True, n_theory=n, Nf=None, reason="limit",
                    x=None, fx=None, a=a, b=b, L=None, iters=0, history=[], Ls=[L0],
                    accuracy_reached=False, points=[])
    h = L0 / (n - 1)
    xs = [a + i * h for i in range(n)]
    xs[-1] = b
    # В double шаг сетки может округлиться вверх. До вызовов f проверяем
    # интервалы вокруг всех внутренних узлов. Один дополнительный узел
    # даёт запас по длине для параметров работы.
    if eps is not None and any(r - l > 2 * eps for l, r in zip(xs, xs[2:])):
        if n + 1 <= max_evals:
            n += 1
            h = L0 / (n - 1)
            xs = [a + i * h for i in range(n)]
            xs[-1] = b
    ev = Evaluator(f, interior_limit=None)
    ev.get(a, "end")
    ev.get(b, "end")
    i = min(range(n), key=lambda j: ev.get(xs[j]))
    lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, n - 1)]
    midpoint = (lo + hi) / 2
    if ev.nf == max_evals and midpoint not in ev.cache:
        return dict(method="grid", exceeded=True, n_theory=n, Nf=ev.nf, reason="limit",
                    x=None, fx=None, a=lo, b=hi, L=hi-lo, iters=1, history=[],
                    Ls=[L0, hi-lo], accuracy_reached=False, points=ev.points)
    if eps is not None and hi - lo > 2 * eps:
        reason = "rounding"
    res = _finish(ev, "grid", lo, hi, [dict(a=a, b=b, n=n, h=h, i_best=i)],
                  [L0, hi - lo], 1, reason, n_nodes=n, exceeded=False)
    return res


# ---------------------------------------------------------------------------
# 2. Дихотомия
# ---------------------------------------------------------------------------
def dichotomy(f, a, b, eps=None, delta=None, budget=None, max_iters=None):
    """На каждом шаге две пробные точки c = m - delta, d = m + delta (m — середина).
    f(c) <= f(d) -> [a, d], иначе [c, b].  L_{k+1} = L_k/2 + delta.
    По умолчанию delta = eps/2 (по точности) или 1e-8 (по бюджету). Шаг стоит 2 вычисления."""
    ev = _new_eval(f, a, b, budget)
    if delta is None:
        delta = eps / 2.0 if eps is not None else 1e-8
    hist, Ls, k = [], [b - a], 0
    reason = None
    while True:
        L = b - a
        if eps is not None and L <= 2 * eps:
            reason = "tolerance"
            break
        if max_iters is not None and k >= max_iters:
            reason = "max_iter"
            break
        m = 0.5 * (a + b)
        c, d = m - delta, m + delta
        if not (a < c < d < b):
            reason = "rounding"          # delta слишком велико / интервал не различим в double
            break
        if not ev.can_interior(sum(x not in ev.cache for x in (c, d))):
            reason = "budget"
            break
        fc, fd = ev.get(c), ev.get(d)
        hist.append(dict(k=k + 1, a=a, b=b, c=c, d=d, fc=fc, fd=fd))
        if fc <= fd:
            b = d
        else:
            a = c
        k += 1
        Ls.append(b - a)
    return _finish(ev, "dichotomy", a, b, hist, Ls, k, reason, delta=delta)


# ---------------------------------------------------------------------------
# 3. Золотое сечение
# ---------------------------------------------------------------------------
def golden(f, a, b, eps=None, budget=None, max_iters=None):
    """c = b - PHI*(b-a), d = a + PHI*(b-a).  f(c) <= f(d) -> [a, d] (старая c становится новой d),
    иначе [c, b] (старая d становится новой c).  Один новый вызов f за шаг; L_{k+1} = PHI*L_k."""
    ev = _new_eval(f, a, b, budget)
    hist, Ls, k = [], [b - a], 0
    if eps is not None and b - a <= 2 * eps:
        return _finish(ev, "golden", a, b, hist, Ls, 0, "tolerance")
    if not ev.can_interior(2):
        return _finish(ev, "golden", a, b, hist, Ls, 0, "budget")
    c, d = b - PHI * (b - a), a + PHI * (b - a)
    if not a < c < d < b:
        return _finish(ev, "golden", a, b, [], [b - a], 0, "rounding")
    fc, fd = ev.get(c), ev.get(d)
    reason = None
    while True:
        k += 1
        hist.append(dict(k=k, a=a, b=b, c=c, d=d, fc=fc, fd=fd))
        if fc <= fd:
            b = d
            d, fd = c, fc
            c = b - PHI * (b - a)
            new = "c"
        else:
            a = c
            c, fc = d, fd
            d = a + PHI * (b - a)
            new = "d"
        Ls.append(b - a)
        if eps is not None and b - a <= 2 * eps:
            reason = "tolerance"
            break
        if max_iters is not None and k >= max_iters:
            reason = "max_iter"
            break
        if not (a < c < d < b):
            reason = "rounding"
            break
        if not ev.can_interior(1):
            reason = "budget"
            break
        if new == "c":
            fc = ev.get(c)
        else:
            fd = ev.get(d)
    return _finish(ev, "golden", a, b, hist, Ls, k, reason)


# ---------------------------------------------------------------------------
# 4. Поиск Фибоначчи
# ---------------------------------------------------------------------------
def fib_numbers(n):
    F = [0, 1, 1]
    while len(F) <= n:
        F.append(F[-1] + F[-2])
    return F


def fib_index_for_eps(L0, eps, delta_frac=0.1):
    """Индекс n по оценке L_final <= (1+delta_frac)*L0/F_n <= 2*eps (n >= 4)."""
    n = 4
    previous, current = 2, 3
    while (1 + delta_frac) * L0 / current > 2 * eps:
        previous, current = current, previous + current
        n += 1
    return n


def fibonacci(f, a, b, eps=None, budget=None, delta_frac=0.1, max_iters=None):
    """Поиск Фибоначчи с индексом плана n.
    Длины: L_j = L0 * F_{n-j} / F_n  (после j сравнений), коэффициент сокращения F_{n-j-1}/F_{n-j}.
    Пробные точки j-го сравнения: c_j = b - L_j, d_j = a + L_j (одна из них — старая, переиспользуется).
    Последнее (n-2)-е сравнение вырождено — обе точки совпали бы в середине; его делаем отдельно:
    берём старую точку r (середину) и u = r + delta, delta = delta_frac * L0/F_n.
    Итог: L_final <= L0/F_n + delta.
      * по точности: n — минимальный индекс с (1+delta_frac)*L0/F_n <= 2*eps;
      * по бюджету N: внутренних вычислений n-1 <= N-3  =>  n = N-2.
    Стоимость: 2 (концы) + (n-1) (внутренние) + 1 (итоговая точка)."""
    L0 = b - a
    if eps is not None and L0 <= 2 * eps:
        return _finish(_new_eval(f, a, b, budget), "fibonacci", a, b, [], [L0], 0, "tolerance")
    if budget is not None:
        n = budget - 2
        if n < 4:
            raise ValueError("бюджет слишком мал для метода Фибоначчи")
    else:
        n = fib_index_for_eps(L0, eps, delta_frac)
    F = fib_numbers(n + 2)
    delta = delta_frac * L0 / F[n]
    ev = _new_eval(f, a, b, budget)
    hist, Ls = [], [L0]
    c, d = b - L0 * F[n - 1] / F[n], a + L0 * F[n - 1] / F[n]      # j = 1
    fc, fd = ev.get(c), ev.get(d)
    k = 0
    reason = None
    for j in range(1, n - 2):                 # стандартные сравнения j = 1 .. n-3
        hist.append(dict(k=j, a=a, b=b, c=c, d=d, fc=fc, fd=fd))
        Lnext = L0 * F[n - j - 1] / F[n]      # L_{j+1}
        if fc <= fd:
            b = d
            d, fd = c, fc
            c = b - Lnext if j < n - 3 else None
            new = "c"
        else:
            a = c
            c, fc = d, fd
            d = a + Lnext if j < n - 3 else None
            new = "d"
        k += 1
        Ls.append(b - a)
        if eps is not None and b - a <= 2 * eps:
            reason = "tolerance"
            break
        if max_iters is not None and k >= max_iters:
            reason = "max_iter"
            break
        if j == n - 3:
            break
        if not ev.can_interior(1):
            reason = "budget"
            break
        if new == "c":
            fc = ev.get(c)
        else:
            fd = ev.get(d)
    if reason is None:
        # последний, вырожденный шаг: r — середина (старая точка), u = r + delta
        r, fr = (d, fd) if c is None else (c, fc)
        if not ev.can_interior(1):
            reason = "budget"
        else:
            u = r + delta
            if not (a < r < u < b):
                reason = "rounding"
            else:
                fu = ev.get(u)
                hist.append(dict(k=n - 2, a=a, b=b, c=r, d=u, fc=fr, fd=fu, last=True))
                if fr <= fu:
                    b = u
                else:
                    a = r
                k += 1
                Ls.append(b - a)
                if eps is not None:
                    reason = "tolerance" if b - a <= 2 * eps else "rounding"
                else:
                    reason = "budget"           # запланированное число шагов исчерпано
    return _finish(ev, "fibonacci", a, b, hist, Ls, k, reason, n_fib=n, delta=delta)


# ---------------------------------------------------------------------------
# 5. Метод Брента
# ---------------------------------------------------------------------------
def parabola_vertex(p1, p2, p3):
    """Квадратичный многочлен P(t) = A (t - t0)^2 + B по трём РАЗЛИЧНЫМ точкам (x_i, f_i).
    Без производных: через разделённые разности
        f12 = (f2 - f1)/(x2 - x1),  f23 = (f3 - f2)/(x3 - x2),  A = (f23 - f12)/(x3 - x1);
    P(t) = f1 + f12 (t - x1) + A (t - x1)(t - x2) = A t^2 + (f12 - A (x1+x2)) t + const,
    выделение полного квадрата даёт вершину
        t0 = (x1 + x2)/2 - f12/(2A).
    Возвращает (t0, A) или (None, A), если многочлен не квадратичный/не выпуклый."""
    (x1, f1), (x2, f2), (x3, f3) = p1, p2, p3
    if x1 == x2 or x2 == x3 or x1 == x3:
        return None, 0.0
    f12 = (f2 - f1) / (x2 - x1)
    f23 = (f3 - f2) / (x3 - x2)
    A = (f23 - f12) / (x3 - x1)
    if not (A > 0.0) or not math.isfinite(A):
        return None, A
    t0 = 0.5 * (x1 + x2) - f12 / (2.0 * A)
    if not math.isfinite(t0):
        return None, A
    return t0, A


def brent(f, a, b, eps, max_iter=500):
    """Метод Брента: золотое сечение + параболическая интерполяция.

    Состояние: [a, b] — скобка, x — лучшая точка, w — вторая лучшая, v — предыдущее значение w;
    d — последний шаг, e — шаг, сделанный перед последним.

    Параболический шаг принимается, только если выполнено ВСЁ:
      (1) точки x, w, v различны, а предпоследний шаг |e| > tol1 (иначе парабола строится по
          практически совпавшим точкам);
      (2) A > 0 (парабола выпукла, вершина — минимум; случай A = 0 — точки на одной прямой);
      (3) вершина t0 строго внутри скобки: a < t0 < b;
      (4) |t0 - x| < |e|/2 — шаг меньше половины предпоследнего (гарантия достаточного сокращения:
          иначе возможна медленная сходимость, шаг вырождается в «топтание» вокруг одной точки);
      (5) вершина не ближе tol2 к концам скобки, иначе шаг заменяется на tol1 в сторону центра.
    Если условия не выполнены — шаг золотого сечения в бОльшую из частей скобки: d = C_GOLD * e'.
    Защита от совпадения точек: любой шаг по модулю не меньше tol1 (новая точка не ближе tol1 к x).
    Критерий остановки: |x - m| <= tol2 - (b - a)/2, где m — середина скобки, tol1 = eps/2, tol2 = 2*tol1 = eps.
    Он эквивалентен max(x - a, b - x) <= eps, откуда b - a <= 2*eps, а при условии, что скобка
    содержит минимум, расстояние от x до X* не больше eps.
    Тип каждого шага сохраняется в history (поле 'type')."""
    ev = Evaluator(f)
    ev.get(a, "end")
    ev.get(b, "end")
    x = w = v = a + C_GOLD * (b - a)
    fx = fw = fv = ev.get(x)
    d = e = 0.0
    hist, Ls = [], [b - a]
    reason = "max_iter"
    it = 0
    floor_used = False
    for it in range(1, max_iter + 1):
        xm = 0.5 * (a + b)
        tol1 = eps / 2.0
        floor = 2.0 * MACH_EPS * abs(x)                       # защита от округления
        if tol1 < floor:
            tol1, floor_used = floor, True
        tol2 = 2.0 * tol1
        if abs(x - xm) <= tol2 - 0.5 * (b - a):
            reason = "tolerance" if not floor_used else "rounding"
            it -= 1
            break
        step_type = None
        parabola_ok = False
        if abs(e) > tol1 and x != w and w != v and x != v:
            t0, A = parabola_vertex((x, fx), (w, fw), (v, fv))
            etemp, e = e, d
            if t0 is not None and a < t0 < b and abs(t0 - x) < 0.5 * abs(etemp):
                d = t0 - x
                step_type = "parabolic"
                u_try = x + d
                if (u_try - a < tol2) or (b - u_try < tol2):          # условие (5)
                    d = math.copysign(tol1, xm - x)
                    step_type = "parabolic->edge(tol1)"
                parabola_ok = True
        if not parabola_ok:
            e = (a - x) if x >= xm else (b - x)
            d = C_GOLD * e
            step_type = "golden"
        if abs(d) >= tol1:
            u = x + d
        else:
            u = x + math.copysign(tol1, d if d != 0 else 1.0)
            step_type += "+min_step"
        if not (a < u < b) or u == x:
            reason = "rounding"
            break
        fu = ev.get(u)
        hist.append(dict(k=it, a=a, b=b, x=x, u=u, type=step_type, fu=fu, fx=fx))
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, w = w, u
                fv, fw = fw, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        Ls.append(b - a)
    return _finish(ev, "brent", a, b, hist, Ls, len(hist), reason,
                   best_x=x, step_types=[h["type"] for h in hist])
