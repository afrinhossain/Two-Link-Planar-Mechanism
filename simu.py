import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
import matplotlib.animation as animation


@dataclass
class Geometry:
    L_AB: float   
    L_BC: float   
    Mb: float
    Mc: float

@dataclass
class Motion:
    w_AB: float   # Counter clockwise
    w_BC: float   # Clockwise

def k_crossprod(v):  
    x, y = v[..., 0], v[..., 1]
    return np.stack([-y, x], axis=-1)

def simulate(geo: Geometry, mot: Motion, N=721):
    L_AB, L_BC, Mb, Mc = geo.L_AB, geo.L_BC, geo.Mb, geo.Mc
    w_AB, w_BC = mot.w_AB, mot.w_BC

    T = 2*np.pi / w_AB
    t = np.linspace(0, T, N, endpoint= False)

    theta_AB = w_AB * t                     
    theta_BC = (w_AB - w_BC) * t              

    rB = np.stack([L_AB*np.sin(theta_AB), L_AB*np.cos(theta_AB)], axis=-1)
    rCB = np.stack([L_BC*np.sin(theta_BC), L_BC*np.cos(theta_BC)], axis=-1)
    rC = rB + rCB

    vB = w_AB * k_crossprod(rB)
    aB = -(w_AB**2) * rB

    w_BC_abs = (w_AB - w_BC)
    vC = vB + w_BC_abs * k_crossprod(rCB)
    aC = aB - (w_BC_abs**2) * rCB

  
    Fdyn = Mb*aB + Mc*aC

    eAB = rB / L_AB
    F_axial = -np.sum(Fdyn * eAB, axis=-1)  # +tension, -compression
    

    angle_deg = np.rad2deg(theta_AB) 
    return angle_deg, F_axial, rB, rC

def find_extrema(ang, Fax):
    i_max = int(np.argmax(Fax))
    i_min = int(np.argmin(Fax))
    return {
        "max": (ang[i_max], Fax[i_max], i_max),
        "min": (ang[i_min], Fax[i_min], i_min),
    }


def animate_links(geo: Geometry, mot: Motion, N=240, interval_ms=30):

    ang, Fax, rB, rC = simulate(geo, mot, N=N)

    A = np.array([0.0, 0.0])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal", adjustable="box")

    lim = 1.1 * (geo.L_AB + geo.L_BC)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    # Link line
    (line,) = ax.plot([], [], marker="o", linewidth=3)

    # Trace of C
    (trace,) = ax.plot([], [], linewidth=1, alpha=0.6)
    C_trace = np.full((N, 2), np.nan)

    # ---------- STATIC TEXT (top left box) ----------
    static_text = ax.text(
        0.02, 0.98,
        f"Geometry:\n"
        f"L_AB = {geo.L_AB} m\n"
        f"L_BC = {geo.L_BC} m\n"
        f"Mb = {geo.Mb} kg\n"
        f"Mc = {geo.Mc} kg\n\n"
        f"Motion:\n"
        f"w_AB = {mot.w_AB} rad/s (CCW)\n"
        f"w_BC = {mot.w_BC} rad/s (CW)",
        transform=ax.transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    # ---------- DYNAMIC TEXT (updates every frame) ----------
    dynamic_text = ax.text(
        0.02, 0.02,
        "",
        transform=ax.transAxes,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    def init():
        line.set_data([], [])
        trace.set_data([], [])
        dynamic_text.set_text("")
        return line, trace, dynamic_text

    def update(k):
        B = rB[k]
        C = rC[k]
        C_trace[k] = C

        xs = [A[0], B[0], C[0]]
        ys = [A[1], B[1], C[1]]
        line.set_data(xs, ys)

        trace.set_data(C_trace[:k+1, 0], C_trace[:k+1, 1])

        dynamic_text.set_text(
            f"AB angle = {ang[k]:.1f}°\n"
            f"F_AB = {Fax[k]:.2f} N"
        )

        return line, trace, dynamic_text

    ani = animation.FuncAnimation(
        fig, update, frames=N, init_func=init, blit=True, interval=interval_ms
    )

    plt.show()
    return ani

if __name__ == "__main__":

    plt.close("all")
    plt.style.use("seaborn-v0_8")


    #Geometry and motion combos to test (5 each for a total of 25 simulations)
    geometries = [
        Geometry(L_AB=0.50, L_BC=0.40, Mb=1.0,  Mc=0.8),   # G1 baseline
        Geometry(L_AB=0.35, L_BC=0.70, Mb=0.8,  Mc=1.5),   # G2 longer BC, heavier C
        Geometry(L_AB=0.70, L_BC=0.30, Mb=1.5,  Mc=0.5),   # G3 longer AB, heavier B
        Geometry(L_AB=0.45, L_BC=1.10, Mb=0.5,  Mc=2.5),   # G4 very long BC, C dominates
        Geometry(L_AB=0.60, L_BC=0.90, Mb=2.0,  Mc=2.0),   # G5 heavy both + medium-long links
    ]
    motions = [
        Motion(w_AB=4.0,  w_BC=2.0),   # M1 moderate AB, BC slower
        Motion(w_AB=6.0,  w_BC=8.0),   # M2 your original: BC faster than AB
        Motion(w_AB=10.0, w_BC=3.0),   # M3 fast AB, BC much slower (big centripetal at B)
        Motion(w_AB=8.0,  w_BC=7.5),   # M4 nearly locked (w_AB - w_BC small)
        Motion(w_AB=3.0,  w_BC=12.0),  # M5 slow AB, very fast BC (w_AB - w_BC large negative)
    ]

   
   

    global_best = {
        "max": {"val": -np.inf, "geo": None, "mot": None, "ang": None},
        "min": {"val":  np.inf, "geo": None, "mot": None, "ang": None},
    }

    for i, geo in enumerate(geometries):

        fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
        axes = axes.flatten()

        fig.suptitle(
            f"Geometry G{i+1} | L_AB={geo.L_AB}, L_BC={geo.L_BC}, Mb={geo.Mb}, Mc={geo.Mc}",
            fontsize=14
        )

        for j, mot in enumerate(motions):
            ang, Fax, rB, rC = simulate(geo, mot)

            ex = find_extrema(ang, Fax)
            ang_max, F_max, _ = ex["max"]
            ang_min, F_min, _ = ex["min"]

            # Track GLOBAL extremes
            if F_max > global_best["max"]["val"]:
                global_best["max"] = {"val": F_max, "geo": i+1, "mot": j+1, "ang": ang_max}
            if F_min < global_best["min"]["val"]:
                global_best["min"] = {"val": F_min, "geo": i+1, "mot": j+1, "ang": ang_min}

            ax = axes[j]
            ax.plot(ang, Fax, linewidth=2, label="F_AB")
            ax.axhline(0, linestyle="--", linewidth=1, color="black")
            ax.axvline(x=0, color='black', linestyle='--', linewidth=1)

            # Highlight extremes with different colors
            ax.scatter([ang_max], [F_max], marker="o", s=60, label="Max tension", color="yellowgreen")
            ax.scatter([ang_min], [F_min], marker="o", s=60, label="Min (most compressive)", color="lightcoral")

            ax.set_title(f"M{j+1}: w_AB={mot.w_AB}, w_BC={mot.w_BC}")
            ax.set_xlabel("AB angle (deg)")
            ax.set_ylabel("Axial force in AB (N)")

            ax.text(ang_max, F_max, f"  max {F_max:.1f}", va="bottom")
            ax.text(ang_min, F_min, f"  min {F_min:.1f}", va="top")

        axes[5].axis("off")  # unused 6th
        plt.tight_layout()
        plt.show()  
        
        best = {"val": -np.inf, "gi": None, "mj": None}

        #Animate the worst case scenario for max tension across all simulations
        for gi, geo in enumerate(geometries):
            for mj, mot in enumerate(motions):
                ang, Fax, *_ = simulate(geo, mot)
                m = Fax.max()
                if m > best["val"]:
                    best = {"val": m, "gi": gi, "mj": mj}

        animate_links(geometries[best["gi"]], motions[best["mj"]])


        print("\nGLOBAL extremes across all geometries & motions:")
        print("Highest tension  :",
            f"G{global_best['max']['geo']}-M{global_best['max']['mot']}",
            f"at {global_best['max']['ang']:.1f} deg -> {global_best['max']['val']:.2f} N")

        print("Most compressive :",
            f"G{global_best['min']['geo']}-M{global_best['min']['mot']}",
            f"at {global_best['min']['ang']:.1f} deg -> {global_best['min']['val']:.2f} N")