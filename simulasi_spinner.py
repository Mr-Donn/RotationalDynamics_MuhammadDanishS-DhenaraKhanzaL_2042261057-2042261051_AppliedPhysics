"""
simulasi_spinner.py
Dinamika rotasi fidget spinner tiga lengan: pengaruh panjang lengan r terhadap waktu putar.
Torsi gesek konstan, dengan opsi hambatan udara kuadratik.

Cara pakai:  python simulasi_spinner.py
Keluaran  :  hasil/ (CSV + ringkasan.json) dan gambar/ (PNG), di samping berkas ini.
Ubah angka hanya pada blok PARAM.
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter

FOLDER = Path(__file__).resolve().parent

# ========================= 1. PARAMETER (ubah di sini) =========================
PARAM = dict(
    n_lengan=3,              # jumlah lengan (rancangan spinner tiga lengan)
    m_beban=0.005,           # massa beban per lengan (kg), asumsi
    I0=1.0e-6,               # inersia badan pusat (kg m^2), asumsi
    tau=1.0e-5,              # torsi gesek bantalan (N m), asumsi, kasus utama
    omega0=30.0,             # kecepatan sudut awal (rad/s), asumsi
    r_cm=[1.5, 2.0, 2.5, 3.0, 3.5, 4.0],   # variasi parameter 1: panjang lengan (cm)
    tau_variasi=[0.5e-5, 1.0e-5, 2.0e-5],  # variasi parameter 2: torsi gesek (N m)
    c_variasi=[0.0, 2.0e-9, 5.0e-9],       # variasi parameter 3: koefisien hambatan udara (N m s^2/rad^2)
    dt=0.01,                 # langkah waktu simulasi (s)
    dt_konvergensi=[0.08, 0.04, 0.02, 0.01, 0.005],
    r_uji_cm=2.5,            # panjang lengan untuk uji manual dan konvergensi (cm)
    c_uji=5.0e-9,            # koefisien hambatan untuk uji konvergensi
    n_pulsa=3,               # pulsa per putaran pada sensor optik (tiga lengan), rancangan
    res_timer=1.0e-3,        # resolusi pewaktu pencacah (s), asumsi
    omega_sensor=[30.0, 10.0, 3.0],        # kecepatan sudut untuk tabel sensor (rad/s)
    res_ukur=1.0e-3,         # resolusi penggaris (m), asumsi
    toleransi_persen=1.0,    # batas lulus uji verifikasi (%)
)


def koma(v, _=None):
    return f"{v:g}".replace(".", ",")


# ========================= 2. MODEL =========================
def inersia(r, P=PARAM):
    """I = I0 + n m r^2   [kg m^2]"""
    return P["I0"] + P["n_lengan"] * P["m_beban"] * np.asarray(r, dtype=float) ** 2


def analitik(I, omega0, tau, c=0.0):
    """Waktu berhenti t_s (s), sudut tempuh (rad), jumlah putaran N untuk
    I d(omega)/dt = -(tau + c omega^2).  c = 0 -> torsi konstan."""
    I = np.asarray(I, dtype=float)
    if c == 0.0:
        t = I * omega0 / tau
        th = I * omega0**2 / (2 * tau)
    else:
        t = I / np.sqrt(c * tau) * np.arctan(omega0 * np.sqrt(c / tau))
        th = I / (2 * c) * np.log(1 + c * omega0**2 / tau)
    return t, th, th / (2 * np.pi)


def simulasi(I, omega0, tau, c, dt, simpan=False):
    """Euler eksplisit. Mengembalikan t_s, N, usaha oleh torsi hambat (J),
    dan bila simpan=True juga larik (t, omega)."""
    w, th, t, W = omega0, 0.0, 0.0, 0.0
    ts, ws = [0.0], [w]
    while True:
        T = tau + c * w * w
        w_b = w - T / I * dt
        if w_b <= 0.0:
            f = w / (w - w_b)
            t += f * dt
            th += w * f * dt
            W += T * w * f * dt
            if simpan:
                ts.append(t)
                ws.append(0.0)
            break
        th += w * dt
        W += T * w * dt
        t += dt
        w = w_b
        if simpan:
            ts.append(t)
            ws.append(w)
    hasil = (t, th / (2 * np.pi), W)
    return (*hasil, np.array(ts), np.array(ws)) if simpan else hasil


def ketidakpastian_I(r, u, P=PARAM):
    """u(I)/I = 2 n m r u / I, hanya dari ketidakpastian pengukuran r."""
    r = np.asarray(r, dtype=float)
    return 2 * P["n_lengan"] * P["m_beban"] * r * u / inersia(r, P)


# ========================= 3. HITUNG DAN VERIFIKASI =========================
def tulis_csv(nama, header, baris, folder):
    folder.mkdir(exist_ok=True)
    with open(folder / nama, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(baris)


def hitung_semua(P=PARAM):
    dt, w0, tau = P["dt"], P["omega0"], P["tau"]
    tol = P["toleransi_persen"]
    r = np.array(P["r_cm"]) / 100.0
    I = inersia(r, P)
    R = {"r": r, "I": I}

    # --- tabel utama (tau utama, c = 0) ---
    t_an, th_an, N_an = analitik(I, w0, tau)
    sim = [simulasi(Ik, w0, tau, 0.0, dt) for Ik in I]
    R["utama"] = dict(
        r=r, I=I, alpha=tau / I, t_an=t_an, t_num=np.array([s[0] for s in sim]),
        N_an=N_an, N_num=np.array([s[1] for s in sim]),
        Ek=0.5 * I * w0**2, L0=I * w0,
    )
    R["utama"]["selisih_N_persen"] = (R["utama"]["N_num"] - N_an) / N_an * 100

    # --- variasi tau ---
    R["variasi_tau"] = []
    for tv in P["tau_variasi"]:
        ta, _, Na = analitik(I, w0, tv)
        sn = [simulasi(Ik, w0, tv, 0.0, dt) for Ik in I]
        R["variasi_tau"].append(dict(tau=tv, t_an=ta, t_num=np.array([s[0] for s in sn]), N_an=Na))

    # --- energi awal sama ---
    E_ref = 0.5 * I[0] * w0**2
    w0_E = np.sqrt(2 * E_ref / I)
    tE_an = np.array([analitik(Ik, wk, tau)[0] for Ik, wk in zip(I, w0_E)])
    tE_num = np.array([simulasi(Ik, wk, tau, 0.0, dt)[0] for Ik, wk in zip(I, w0_E)])
    R["energi_sama"] = dict(E_ref=E_ref, omega0=w0_E, t_an=tE_an, t_num=tE_num)

    # --- hambatan udara ---
    R["drag"] = []
    for c in P["c_variasi"]:
        ta, _, Na = analitik(I, w0, tau, c)
        sn = [simulasi(Ik, w0, tau, c, dt) for Ik in I]
        R["drag"].append(dict(c=c, t_an=ta, N_an=Na, t_num=np.array([s[0] for s in sn]),
                              N_num=np.array([s[1] for s in sn])))

    # --- verifikasi ---
    uji = []
    ru = P["r_uji_cm"] / 100
    # V1 hitungan manual (r = 2,5 cm): I = 1e-6 + 3 * 0,005 * 0,025^2
    I_man = 1.0e-6 + 3 * 0.005 * 0.025**2
    t_man = I_man * w0 / tau
    N_man = I_man * w0**2 / (4 * np.pi * tau)
    ts_, Ns_, _ = simulasi(I_man, w0, tau, 0.0, dt)
    uji.append(("V1a Waktu berhenti, hitungan manual (s)", ts_, t_man, abs(ts_ - t_man) / t_man * 100, abs(ts_ - t_man) / t_man * 100 < tol))
    uji.append(("V1b Jumlah putaran, hitungan manual (putaran)", Ns_, N_man, abs(Ns_ - N_man) / N_man * 100, abs(Ns_ - N_man) / N_man * 100 < tol))
    # V2 t_s sebanding dengan I (c = 0)
    rasio_t = R["utama"]["t_num"][-1] / R["utama"]["t_num"][0]
    rasio_I = I[-1] / I[0]
    s2 = abs(rasio_t - rasio_I) / rasio_I * 100
    uji.append(("V2 Rasio t_s(4,0)/t_s(1,5) terhadap rasio I", rasio_t, rasio_I, s2, s2 < tol))
    # V3 usaha torsi = energi kinetik awal (c = 0 dan c > 0)
    s3 = 0.0
    for c in P["c_variasi"]:
        for Ik in I:
            Wk = simulasi(Ik, w0, tau, c, dt)[2]
            s3 = max(s3, abs(Wk - 0.5 * Ik * w0**2) / (0.5 * Ik * w0**2) * 100)
    uji.append(("V3 Usaha torsi hambat = energi kinetik awal (selisih maks.)", s3, 0.0, s3, s3 < tol))
    # V4 pembanding analitik dengan hambatan udara
    s4 = 0.0
    for rec in R["drag"]:
        s4 = max(s4, float(np.max(np.abs(rec["t_num"] - rec["t_an"]) / rec["t_an"] * 100)))
        s4 = max(s4, float(np.max(np.abs(rec["N_num"] - rec["N_an"]) / rec["N_an"] * 100)))
    uji.append(("V4 Simulasi terhadap solusi analitik, semua r dan c (selisih maks.)", s4, 0.0, s4, s4 < tol))
    # V5 energi sama: t_s sebanding dengan akar I
    rt = tE_num[-1] / tE_num[0]
    rI = np.sqrt(I[-1] / I[0])
    s5 = abs(rt - rI) / rI * 100
    uji.append(("V5 Energi sama: t_s(4,0)/t_s(1,5) terhadap akar rasio I", rt, rI, s5, s5 < tol))
    # V6 batas c -> 0 : c sangat kecil menyamai torsi konstan
    ta_c, _, _ = analitik(I_man, w0, tau, 1e-18)
    s6 = abs(ta_c - t_man) / t_man * 100
    uji.append(("V6 Batas c menuju 0 (c = 1e-18) menyamai torsi konstan", ta_c, t_man, s6, s6 < 1e-6))
    # V7 konvergensi
    dts = np.array(P["dt_konvergensi"])
    Nan0 = analitik(I_man, w0, tau)[2]
    eN = np.array([abs(simulasi(I_man, w0, tau, 0.0, d)[1] - Nan0) / Nan0 * 100 for d in dts])
    ta_d, _, _ = analitik(I_man, w0, tau, P["c_uji"])
    et = np.array([abs(simulasi(I_man, w0, tau, P["c_uji"], d)[0] - ta_d) / ta_d * 100 for d in dts])
    oN = float(np.polyfit(np.log10(dts), np.log10(eN), 1)[0])
    ot = float(np.polyfit(np.log10(dts), np.log10(et), 1)[0])
    uji.append(("V7a Orde konvergensi jumlah putaran (c = 0)", oN, 1.0, abs(oN - 1) * 100, 0.8 <= oN <= 1.2))
    uji.append(("V7b Orde konvergensi waktu berhenti (c > 0)", ot, 1.0, abs(ot - 1) * 100, 0.8 <= ot <= 1.2))
    R["konvergensi"] = dict(dt=dts, galat_N=eN, galat_t=et, orde_N=oN, orde_t=ot)
    R["verifikasi"] = uji

    # --- instrumentasi ---
    u = P["res_ukur"] / (2 * np.sqrt(3))
    uI = ketidakpastian_I(r, u, P) * 100
    Tp = [2 * np.pi / (P["n_pulsa"] * wk) for wk in P["omega_sensor"]]
    R["instrumen"] = dict(
        u_baku_mm=u * 1000, uI_persen=uI,
        omega=P["omega_sensor"], f_putar=[wk / (2 * np.pi) for wk in P["omega_sensor"]],
        T_pulsa=Tp, res_rel_persen=[P["res_timer"] / T * 100 for T in Tp],
    )
    return R


def simpan_hasil(R, P=PARAM):
    folder = FOLDER / "hasil"
    u = R["utama"]
    tulis_csv("tabel_utama.csv",
              ["r_m", "I_kg_m2", "alpha_rad_s2", "t_an_s", "t_num_s", "N_an", "N_num", "Ek_J", "L0_kg_m2_s", "selisih_N_persen"],
              zip(*[u[k] for k in ["r", "I", "alpha", "t_an", "t_num", "N_an", "N_num", "Ek", "L0", "selisih_N_persen"]]), folder)
    baris = []
    for rec in R["variasi_tau"]:
        for rr, a, b in zip(R["r"], rec["t_an"], rec["t_num"]):
            baris.append([rec["tau"], rr, a, b])
    tulis_csv("variasi_tau.csv", ["tau_N_m", "r_m", "t_an_s", "t_num_s"], baris, folder)
    e = R["energi_sama"]
    tulis_csv("energi_sama.csv", ["r_m", "omega0_rad_s", "t_an_s", "t_num_s"],
              zip(R["r"], e["omega0"], e["t_an"], e["t_num"]), folder)
    baris = []
    for rec in R["drag"]:
        for rr, a, b in zip(R["r"], rec["t_an"], rec["t_num"]):
            baris.append([rec["c"], rr, a, b])
    tulis_csv("hambatan_udara.csv", ["c", "r_m", "t_an_s", "t_num_s"], baris, folder)
    tulis_csv("verifikasi.csv", ["uji", "nilai_numerik", "pembanding", "selisih_persen", "lulus"],
              [[a, b, c, d, "ya" if f else "tidak"] for a, b, c, d, f in R["verifikasi"]], folder)
    k = R["konvergensi"]
    tulis_csv("konvergensi.csv", ["dt_s", "galat_N_persen", "galat_t_persen"],
              zip(k["dt"], k["galat_N"], k["galat_t"]), folder)
    i = R["instrumen"]
    tulis_csv("sensor.csv", ["omega_rad_s", "f_putar_Hz", "T_pulsa_s", "resolusi_relatif_persen"],
              zip(i["omega"], i["f_putar"], i["T_pulsa"], i["res_rel_persen"]), folder)

    def ke_py(o):
        if isinstance(o, dict):
            return {a: ke_py(b) for a, b in o.items()}
        if isinstance(o, (list, tuple)):
            return [ke_py(b) for b in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o
    with open(folder / "ringkasan.json", "w", encoding="utf-8") as f:
        json.dump(ke_py({"param": P, **R}), f, indent=1, ensure_ascii=False)


# ========================= 4. GRAFIK =========================
WARNA = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKER = ["o", "s", "^", "D", "v", "P"]
GARIS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]


def gaya():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300,
        "xtick.direction": "out", "ytick.direction": "out",
    })


def _koma_axes(ax, x=True, y=True):
    if x:
        ax.xaxis.set_major_formatter(FuncFormatter(koma))
    if y:
        ax.yaxis.set_major_formatter(FuncFormatter(koma))


def gambar_skema(P=PARAM):
    gaya()
    r = 0.040
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.set_aspect("equal")
    ax.axis("off")
    sudut = np.deg2rad([90, 210, 330])
    for a in sudut:
        ax.plot([0, r * np.cos(a)], [0, r * np.sin(a)], color="0.35", lw=4, solid_capstyle="round")
        ax.add_patch(Circle((r * np.cos(a), r * np.sin(a)), 0.011, fc="#9ecae1", ec="k", lw=1.0, zorder=3))
    ax.add_patch(Circle((0, 0), 0.013, fc="0.75", ec="k", lw=1.0, zorder=4))
    ax.plot([0], [0], "k.", ms=4, zorder=5)
    # jari-jari r
    ax.annotate("", (-0.022, r), (-0.022, 0), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(-0.030, r / 2, "$r$", fontsize=8, ha="right", va="center")
    ax.text(-0.016, r + 0.012, "beban $m$", fontsize=7, ha="right", va="center")
    ax.annotate("poros, $I_0$", (0, -0.013), (0, -0.052), fontsize=7, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))

    def busur(a0, a1, warna, ls):
        t = np.deg2rad(np.linspace(a0, a1, 40))
        R_ = 0.062
        ax.plot(R_ * np.cos(t[:-1]), R_ * np.sin(t[:-1]), color=warna, lw=1.3, ls=ls)
        ax.annotate("", (R_ * np.cos(t[-1]), R_ * np.sin(t[-1])), (R_ * np.cos(t[-3]), R_ * np.sin(t[-3])),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color=warna))
    busur(8, 62, "#0072B2", "-")      # arah putar (berlawanan jarum jam)
    busur(-8, -62, "#D55E00", "--")   # torsi gesek (searah jarum jam, melawan putaran)
    ax.text(0.071, 0.036, r"$\omega$", fontsize=8, color="#0072B2", ha="left", va="center")
    ax.text(0.071, -0.036, r"$\tau$ (gesek)", fontsize=7, color="#9a3b00", ha="left", va="center")
    ax.set_xlim(-0.075, 0.125)
    ax.set_ylim(-0.065, 0.065)
    return fig


def gambar_omega(R, P=PARAM):
    gaya()
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for k, (rr, Ik) in enumerate(zip(R["r"], R["I"])):
        _, _, _, ts_, ws_ = simulasi(Ik, P["omega0"], P["tau"], 0.0, P["dt"], simpan=True)
        ax.plot(ts_, ws_, color=cmap(0.9 * k / (len(R["r"]) - 1)), lw=1.5, label=f"$r$ = {koma(round(rr*100, 1))} cm")
    ax.set_xlabel("Waktu $t$ (s)")
    ax.set_ylabel(r"Kecepatan sudut $\omega$ (rad/s)")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 32)
    ax.legend(loc="upper right", ncol=2, handlelength=1.6, columnspacing=1.0, labelspacing=0.3)
    _koma_axes(ax)
    fig.tight_layout()
    return fig


def gambar_tau(R, P=PARAM):
    gaya()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    rc = R["r"] * 100
    rh = np.linspace(rc.min(), rc.max(), 100) / 100
    for i, rec in enumerate(R["variasi_tau"]):
        ax.plot(rh * 100, analitik(inersia(rh, P), P["omega0"], rec["tau"])[0], color=WARNA[i], ls=GARIS[i], lw=1.4,
                label=r"$\tau$ = " + koma(rec["tau"] * 1e5) + r"$\times10^{-5}$ N m")
        ax.plot(rc, rec["t_num"], marker=MARKER[i], color=WARNA[i], ms=4.5, mfc="white", mew=1.1, ls="none")
    ax.set_xlabel("Panjang lengan $r$ (cm)")
    ax.set_ylabel("Waktu berhenti $t_s$ (s)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", handlelength=2.0, labelspacing=0.3)
    _koma_axes(ax)
    fig.tight_layout()
    return fig


def gambar_energi(R, P=PARAM):
    gaya()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    rc = R["r"] * 100
    rh = np.linspace(rc.min(), rc.max(), 100) / 100
    Ih = inersia(rh, P)
    ax.plot(rh * 100, analitik(Ih, P["omega0"], P["tau"])[0], color=WARNA[0], ls=GARIS[0], lw=1.4, label=r"$\omega_0$ sama (30 rad/s)")
    ax.plot(rc, R["utama"]["t_num"], marker=MARKER[0], color=WARNA[0], ms=4.5, mfc="white", mew=1.1, ls="none")
    E = R["energi_sama"]
    ax.plot(rh * 100, np.sqrt(2 * E["E_ref"] * Ih) / P["tau"], color=WARNA[1], ls=GARIS[1], lw=1.4, label="energi awal sama")
    ax.plot(rc, E["t_num"], marker=MARKER[1], color=WARNA[1], ms=4.5, mfc="white", mew=1.1, ls="none")
    ax.set_xlabel("Panjang lengan $r$ (cm)")
    ax.set_ylabel("Waktu berhenti $t_s$ (s)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", handlelength=2.0, labelspacing=0.3)
    _koma_axes(ax)
    fig.tight_layout()
    return fig


def gambar_drag(R, P=PARAM):
    gaya()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    rc = R["r"] * 100
    rh = np.linspace(rc.min(), rc.max(), 100) / 100
    for i, rec in enumerate(R["drag"]):
        lab = "tanpa hambatan udara" if rec["c"] == 0 else r"$c$ = " + koma(rec["c"] * 1e9) + r"$\times10^{-9}$"
        ax.plot(rh * 100, analitik(inersia(rh, P), P["omega0"], P["tau"], rec["c"])[0], color=WARNA[i], ls=GARIS[i], lw=1.4, label=lab)
        ax.plot(rc, rec["t_num"], marker=MARKER[i], color=WARNA[i], ms=4.5, mfc="white", mew=1.1, ls="none")
    ax.set_xlabel("Panjang lengan $r$ (cm)")
    ax.set_ylabel("Waktu berhenti $t_s$ (s)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", handlelength=2.0, labelspacing=0.3)
    _koma_axes(ax)
    fig.tight_layout()
    return fig


def gambar_konvergensi(R, P=PARAM):
    gaya()
    k = R["konvergensi"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    dt = k["dt"]
    ax.loglog(dt, k["galat_N"], "o-", color=WARNA[0], mfc="white", mew=1.1, ms=5, label=f"putaran $N$, $c=0$ (orde {koma(round(k['orde_N'], 2))})")
    ax.loglog(dt, k["galat_t"], "s--", color=WARNA[1], mfc="white", mew=1.1, ms=5, label=f"waktu $t_s$, $c>0$ (orde {koma(round(k['orde_t'], 2))})")
    ref = k["galat_N"][0] * (dt / dt[0])
    ax.loglog(dt, ref, ":", color="0.35", lw=1.0, label="kemiringan 1")
    ax.set_xticks(dt)
    ax.minorticks_off()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: koma(v)))
    ax.set_xlabel(r"Langkah waktu $\Delta t$ (s)")
    ax.set_ylabel("Galat relatif (%)")
    ax.legend(loc="upper left", handlelength=2.2, labelspacing=0.3)
    fig.tight_layout()
    return fig


def simpan_gambar(R, P=PARAM):
    folder = FOLDER / "gambar"
    folder.mkdir(exist_ok=True)
    pembuat = {
        "gambar1_skema.png": lambda: gambar_skema(P),
        "gambar2_omega.png": lambda: gambar_omega(R, P),
        "gambar3_tau.png": lambda: gambar_tau(R, P),
        "gambar4_energi.png": lambda: gambar_energi(R, P),
        "gambar5_hambatan.png": lambda: gambar_drag(R, P),
        "gambar6_konvergensi.png": lambda: gambar_konvergensi(R, P),
    }
    for nama, f in pembuat.items():
        fig = f()
        fig.savefig(folder / nama, bbox_inches="tight")
        plt.close(fig)


# ========================= 5. PROGRAM UTAMA =========================
def main():
    R = hitung_semua(PARAM)
    simpan_hasil(R, PARAM)
    simpan_gambar(R, PARAM)
    print("Uji verifikasi:")
    for nama, a, b, s, ok in R["verifikasi"]:
        print(f"  {nama:70s} {a:12.5f} {b:12.5f} {s:10.5f} {'LULUS' if ok else 'GAGAL'}")
    print("Selesai. Lihat folder hasil/ dan gambar/.")
    return R


if __name__ == "__main__":
    main()
