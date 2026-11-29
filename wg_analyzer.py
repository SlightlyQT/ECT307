#!/usr/bin/env python3
"""ECT307 (Microwave Engineering) - Group Programming Assignment
Rectangular waveguide mode and propagation analyzer (air filled)

IIIT Kota, B.Tech. ECE, Semester V          Date: 29 November 2026
Submitted to: Prof. Chetna Sharma
Group members:
    Aanjanay           2024kuec2014
    Shlok Mhatre       2024kuec2057
    Galam Sreevenkata Avinash  2024kuec2024
    Gauransh Sattavan  2024kuec2025
    Tanmay Sharma      2024kuec2006

Run:  python wg_analyzer.py          (interactive)
      python wg_analyzer.py --demo   (two test cases, no input needed)
"""
import math, argparse

C, ETA0, REL_TOL = 2.99792458e8, 376.730313668, 1e-6


# ---------------- record for one mode ----------------
class Mode:
    # holds name, fc and all the propagation stuff for one TE/TM mode
    def __init__(self, kind, m, n, a, b):
        self.kind, self.m, self.n = kind, m, n
        self.name = f"{kind}{m}{n}"
        self.fc = 0.5 * C * math.hypot(m / a, n / b)       # in Hz
        self.status = "-"
        self.beta = self.vp = self.vg = self.z_te = self.z_tm = None

    def analyse(self, f):
        # f is in Hz. r = sqrt(1-(fc/f)^2), only valid above cutoff
        r = math.sqrt(1 - (self.fc / f) ** 2) if f > self.fc else 0.0
        if r <= 0:                                          # below cutoff, dont divide by r
            self.status = "Evanescent"
            self.beta = self.vp = self.vg = self.z_te = self.z_tm = None
            return
        self.status = "Propagating"
        self.beta = 2 * math.pi * f / C * r
        self.vp, self.vg = C / r, C * r
        self.z_te = ETA0 / r if self.kind == "TE" else None
        self.z_tm = ETA0 * r if self.kind == "TM" else None


# ---------------- mode generation ----------------
def generate_modes(a, b, m_max, n_max):
    # TE needs m+n>0, TM needs both m,n>=1. set of names so no duplicates
    modes, seen = [], set()
    for kind in ("TE", "TM"):
        for m in range(m_max + 1):
            for n in range(n_max + 1):
                ok = (m + n > 0) if kind == "TE" else (m >= 1 and n >= 1)
                if ok and f"{kind}{m}{n}" not in seen:
                    seen.add(f"{kind}{m}{n}")
                    modes.append(Mode(kind, m, n, a, b))
    return modes


# ---------------- sorting / searching ----------------
def near_equal(x, y):
    return abs(x - y) / max(x, y) <= REL_TOL

def merge_sort(arr):
    # manual merge sort on fc, stable, O(N log N)
    if len(arr) <= 1:
        return arr[:]
    mid = len(arr) // 2
    L, R = merge_sort(arr[:mid]), merge_sort(arr[mid:])
    out, i, j = [], 0, 0
    while i < len(L) and j < len(R):
        # if fc's are basically same take left one, keeps original order (float noise safe)
        if near_equal(L[i].fc, R[j].fc) or L[i].fc <= R[j].fc:
            out.append(L[i]); i += 1
        else:
            out.append(R[j]); j += 1
    return out + L[i:] + R[j:]

def lower_bound(fcs, x):
    # first index where fcs[idx] >= x
    lo, hi = 0, len(fcs)
    while lo < hi:
        mid = (lo + hi) // 2
        if fcs[mid] < x: lo = mid + 1
        else: hi = mid
    return lo

def upper_bound(fcs, x):
    # first index where fcs[idx] > x
    lo, hi = 0, len(fcs)
    while lo < hi:
        mid = (lo + hi) // 2
        if fcs[mid] <= x: lo = mid + 1
        else: hi = mid
    return lo

def degenerate_groups(sorted_modes):
    # list is already sorted so equal fc's sit next to each other, just walk through
    groups, cur = [], [sorted_modes[0]]
    for md in sorted_modes[1:]:
        if near_equal(cur[-1].fc, md.fc): cur.append(md)
        else:
            groups.append(cur); cur = [md]
    groups.append(cur)
    return [g for g in groups if len(g) > 1]


# ---------------- printing ----------------
def fmt(x, spec): return "N/A" if x is None else format(x, spec)

def print_sorted_table(modes):
    print(f"{'Rank':>4} {'Mode':<6} {'fc (GHz)':>10} {'Status':<12}")
    for i, m in enumerate(modes, 1):
        print(f"{i:>4} {m.name:<6} {m.fc/1e9:>10.4f} {m.status:<12}")

def print_prop_table(modes):
    print(f"{'Mode':<6} {'fc(GHz)':>8} {'beta(rad/m)':>12} {'vp(1e8 m/s)':>12} "
          f"{'vg(1e8 m/s)':>12} {'Z_TE(ohm)':>10} {'Z_TM(ohm)':>10}")
    for m in modes:
        print(f"{m.name:<6} {m.fc/1e9:>8.4f} {fmt(m.beta,'12.2f'):>12} "
              f"{fmt(m.vp and m.vp/1e8,'12.4f'):>12} {fmt(m.vg and m.vg/1e8,'12.4f'):>12} "
              f"{fmt(m.z_te,'10.2f'):>10} {fmt(m.z_tm,'10.2f'):>10}")

def show_list(title, lst):
    print(f"{title}: " + (", ".join(m.name for m in lst) if lst else "none"))

def lookup(index, name):
    m = index.get(name.strip().upper())
    if m is None: print(f"Mode '{name}' not found in generated set.")
    else:
        print(f"{m.name}: fc = {m.fc/1e9:.4f} GHz, status = {m.status}")
        if m.status == "Propagating":
            print(f"  beta={m.beta:.2f} rad/m, vp={m.vp:.4e} m/s, vg={m.vg:.4e} m/s, "
                  f"Z={'Z_TE' if m.kind=='TE' else 'Z_TM'}={(m.z_te or m.z_tm):.2f} ohm")

def search_propagating(srt, fcs, f):
    k = lower_bound(fcs, f)                    # everything before k has fc < f
    show_list(f"Modes with fc < {f/1e9:g} GHz ({k})", srt[:k])

def search_range(srt, fcs, lo, hi):
    i, j = lower_bound(fcs, lo), upper_bound(fcs, hi)
    show_list(f"Modes with {lo/1e9:g} <= fc <= {hi/1e9:g} GHz ({j-i})", srt[i:j])


# ---------------- main analysis ----------------
def analyse(a_mm, b_mm, f_ghz, m_max, n_max):
    a, b, f = a_mm * 1e-3, b_mm * 1e-3, f_ghz * 1e9          # mm->m, GHz->Hz
    modes = generate_modes(a, b, m_max, n_max)
    for m in modes: m.analyse(f)
    srt = merge_sort(modes)
    fcs = [m.fc for m in srt]
    print(f"\n=== a={a_mm} mm, b={b_mm} mm, f={f_ghz} GHz, m_max={m_max}, n_max={n_max} ===")
    show_list(f"\nGenerated modes ({len(modes)})", modes)
    print("\n-- Modes sorted by cutoff frequency (Merge Sort) --"); print_sorted_table(srt)
    print(f"\nDominant mode: {srt[0].name} (fc = {srt[0].fc/1e9:.4f} GHz)")
    show_list("First five modes", srt[:5])
    print("\n-- Degenerate / near-degenerate groups (rel. tol 1e-6) --")
    dg = degenerate_groups(srt)
    for g in dg: print(f"  fc = {g[0].fc/1e9:.4f} GHz : " + ", ".join(m.name for m in g))
    if not dg: print("  none")
    prop = [m for m in srt if m.status == "Propagating"]
    print(f"\n-- Propagation parameters at {f_ghz} GHz --")
    print(f"Propagating modes: {len(prop)} of {len(srt)}")
    show_list("Evanescent", [m for m in srt if m.status == "Evanescent"])
    if prop:
        print_prop_table(prop)
        vmax = max(m.vp for m in prop); vmin = min(m.vg for m in prop)
        # list all ties too (square guide has degenerate modes)
        show_list("Highest vp", [m for m in prop if math.isclose(m.vp, vmax, rel_tol=1e-9)])
        show_list("Lowest  vg", [m for m in prop if math.isclose(m.vg, vmin, rel_tol=1e-9)])
    return srt, fcs, {m.name: m for m in modes}

def demo_searches(srt, fcs, index, f_ghz):
    print("\n-- Search demo --")
    lookup(index, "TE10"); lookup(index, "TM11"); lookup(index, "TE99")   # TE99 should fail
    search_propagating(srt, fcs, f_ghz * 1e9)
    search_range(srt, fcs, 10e9, 20e9)

def menu(srt, fcs, index, f_ghz):
    while True:
        c = input("\n[1] Mode lookup  [2] Propagating modes (fc<f)  [3] fc range  "
                  "[4] Exit > ").strip()
        try:
            if c == "1": lookup(index, input("Mode (e.g. TE10): "))
            elif c == "2":
                f = input(f"f in GHz [{f_ghz}]: ").strip()
                search_propagating(srt, fcs, float(f or f_ghz) * 1e9)
            elif c == "3":
                lo, hi = float(input("f_low GHz: ")), float(input("f_high GHz: "))
                if lo > hi: print("f_low must be <= f_high"); continue
                search_range(srt, fcs, lo * 1e9, hi * 1e9)
            elif c == "4": break
            else: print("Invalid choice.")
        except ValueError:
            print("Invalid numeric input.")

def read(prompt, typ, cond, msg):
    # keep asking till input is ok
    while True:
        try:
            v = typ(input(prompt))
            if cond(v): return v
        except ValueError: pass
        print("  Invalid:", msg)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true", help="run the two test cases, no input needed")
    if ap.parse_args().demo:
        for args in [(22.86, 10.16, 10, 3, 3), (20, 20, 12, 2, 2)]:
            demo_searches(*analyse(*args), args[2])
        return
    a = read("Broad dimension a (mm): ", float, lambda x: x > 0, "a > 0")
    b = read("Narrow dimension b (mm): ", float, lambda x: 0 < x <= a, "0 < b <= a")
    f = read("Operating frequency f (GHz): ", float, lambda x: x > 0, "f > 0")
    # indices capped at 9: mode names are built from single digits, so e.g. TE1,11 and TE11,1
    # would both become "TE111" and one mode would be silently dropped
    mm = read("m_max (0-9): ", int, lambda x: 0 <= x <= 9, "integer from 0 to 9")
    nm = read("n_max (0-9): ", int, lambda x: 0 <= x <= 9, "integer from 0 to 9")
    if mm + nm == 0: return print("No valid modes: need m_max + n_max > 0.")
    menu(*analyse(a, b, f, mm, nm), f)

if __name__ == "__main__":
    main()
