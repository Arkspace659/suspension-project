import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# ==============================================================================
# 1. EXACT HARDPOINTS FROM CATIA V5 MODEL (Left Side, mm, ISO-adapted frame)
# ==============================================================================
LCA_F = np.array([-140.0, 320.0, -115.0])
LCA_R = np.array([ 140.0, 320.0, -115.0])
LBJ_0 = np.array([   5.0, 710.0, -125.0])

UCA_F = np.array([-110.0, 415.0,  155.0])
UCA_R = np.array([ 110.0, 415.0,  155.0])
UBJ_0 = np.array([ -15.0, 675.0,  145.0])

DAMPER_LOW_0 = np.array([  5.0, 535.0, -100.0])
DAMPER_TOP   = np.array([  5.0, 425.0,  330.0])
HUB_0        = np.array([  0.0, 780.0,    0.0])

# Rigid lengths
L_LCA_F = np.linalg.norm(LBJ_0 - LCA_F)
L_LCA_R = np.linalg.norm(LBJ_0 - LCA_R)
L_UCA_F = np.linalg.norm(UBJ_0 - UCA_F)
L_UCA_R = np.linalg.norm(UBJ_0 - UCA_R)
L_KPI   = np.linalg.norm(UBJ_0 - LBJ_0)

# Damper attachment local fraction along LCA (projection on LCA plane)
LCA_axis = LCA_R - LCA_F
LCA_axis_u = LCA_axis / np.linalg.norm(LCA_axis)
LCA_mid = 0.5 * (LCA_F + LCA_R)
L_DAMPER_0 = np.linalg.norm(DAMPER_TOP - DAMPER_LOW_0)

# ==============================================================================
# 2. 3D KINEMATIC SOLVER (EXACT SPHERICAL / REVOLUTE CLOSURE)
# ==============================================================================
def rodrigues(v, k, theta):
    """Rotate vector v around unit axis k by angle theta (rad)."""
    return (v * np.cos(theta)
            + np.cross(k, v) * np.sin(theta)
            + k * np.dot(k, v) * (1.0 - np.cos(theta)))

def solve_kinematics(theta_lca_deg):
    """Given LCA rotation angle around its chassis pivot axis (deg), solve UCA angle & upright pose."""
    theta_lca = np.radians(theta_lca_deg)
    # LCA rotates around X-axis (LCA_F -> LCA_R)
    lbj = LCA_mid + rodrigues(LBJ_0 - LCA_mid, LCA_axis_u, theta_lca)
    damper_low = LCA_mid + rodrigues(DAMPER_LOW_0 - LCA_mid, LCA_axis_u, theta_lca)

    # UCA rotates around X-axis (UCA_F -> UCA_R)
    uca_axis_u = (UCA_R - UCA_F) / np.linalg.norm(UCA_R - UCA_F)
    uca_mid = 0.5 * (UCA_F + UCA_R)

    def residual(theta_uca):
        ubj = uca_mid + rodrigues(UBJ_0 - uca_mid, uca_axis_u, theta_uca[0])
        return [np.linalg.norm(ubj - lbj) - L_KPI]

    theta_uca = fsolve(residual, [theta_lca])[0]
    ubj = uca_mid + rodrigues(UBJ_0 - uca_mid, uca_axis_u, theta_uca)

    # Upright rigid body frame: KPI vector (LBJ -> UBJ) and Hub position
    # Rotate (HUB_0 - LBJ_0) by the rotation between KPI_0 and KPI
    kpi_0 = (UBJ_0 - LBJ_0) / L_KPI
    kpi   = (ubj - lbj) / np.linalg.norm(ubj - lbj)
    rot_axis = np.cross(kpi_0, kpi)
    sin_a = np.linalg.norm(rot_axis)
    if sin_a > 1e-10:
        rot_axis /= sin_a
        angle = np.arcsin(np.clip(sin_a, -1.0, 1.0))
        hub = lbj + rodrigues(HUB_0 - LBJ_0, rot_axis, angle)
        wheel_axis = rodrigues(np.array([0.0, 1.0, 0.0]), rot_axis, angle)
    else:
        hub = lbj + (HUB_0 - LBJ_0)
        wheel_axis = np.array([0.0, 1.0, 0.0])

    # Camber angle (deg): negative when top of wheel tilts inboard (-Y for Left)
    camber_deg = -np.degrees(np.arcsin(np.clip(wheel_axis[2], -1.0, 1.0)))

    # Instantaneous center (IC) in Y-Z plane (front view) for Roll Center height
    # Line 1: LCA_mid(Y,Z) -> lbj(Y,Z); Line 2: UCA_mid(Y,Z) -> ubj(Y,Z)
    y1, z1 = LCA_mid[1], LCA_mid[2]
    y2, z2 = lbj[1], lbj[2]
    y3, z3 = uca_mid[1], uca_mid[2]
    y4, z4 = ubj[1], ubj[2]
    denom = (y1 - y2)*(z3 - z4) - (z1 - z2)*(y3 - y4)
    if abs(denom) > 1e-6:
        y_ic = ((y1*z2 - z1*y2)*(y3 - y4) - (y1 - y2)*(y3*z4 - z3*y4)) / denom
        z_ic = ((y1*z2 - z1*y2)*(z3 - z4) - (z1 - z2)*(y3*z4 - z3*y4)) / denom
        # Tire contact patch at (Y_hub, Z_ground = -315.0)
        y_cp, z_cp = hub[1], -315.0 + hub[2]
        # Line from contact patch to IC, evaluated at Y = 0 (vehicle centerline)
        z_rc_rel = z_cp + (z_ic - z_cp) * (0.0 - y_cp) / (y_ic - y_cp)
        z_rc_ground = z_rc_rel + 315.0  # height above ground (mm)
    else:
        z_rc_ground = np.nan

    # Damper length & coilover-to-UCA clearance check
    L_damper = np.linalg.norm(DAMPER_TOP - damper_low)
    # Closest point on damper axis to UCA plane (Z = 155)
    t_uca = (ubj[2] - damper_low[2]) / (DAMPER_TOP[2] - damper_low[2])
    damper_at_uca = damper_low + t_uca * (DAMPER_TOP - damper_low)
    # UCA arms at Y = damper_at_uca[1]
    frac = (damper_at_uca[1] - UCA_F[1]) / (ubj[1] - UCA_F[1])
    x_uca_f = UCA_F[0] + frac * (ubj[0] - UCA_F[0]) + 14.0  # inner edge
    x_uca_r = UCA_R[0] + frac * (ubj[0] - UCA_R[0]) - 14.0  # inner edge
    clearance_f = (damper_at_uca[0] - 43.0) - x_uca_f
    clearance_r = x_uca_r - (damper_at_uca[0] + 43.0)
    min_clearance = min(clearance_f, clearance_r)

    return {
        "theta_lca": theta_lca_deg,
        "theta_uca": np.degrees(theta_uca),
        "z_wheel": hub[2],
        "y_scrub": hub[1] - HUB_0[1],
        "camber": camber_deg,
        "z_rc": z_rc_ground,
        "d_damper": L_DAMPER_0 - L_damper,  # positive = compression
        "clearance": min_clearance,
        "lbj": lbj,
        "ubj": ubj,
        "hub": hub,
    }

# Sweep LCA angle to cover Z_wheel in [-70, +70] mm
angles = np.linspace(-11.0, 11.0, 89)
results = [solve_kinematics(a) for a in angles]

z_w = np.array([r["z_wheel"] for r in results])
mask = (z_w >= -72.0) & (z_w <= 72.0)
results = [r for r, m in zip(results, mask) if m]

z_w = np.array([r["z_wheel"] for r in results])
camber = np.array([r["camber"] for r in results])
scrub = np.array([r["y_scrub"] for r in results])
z_rc = np.array([r["z_rc"] for r in results])
d_damp = np.array([r["d_damper"] for r in results])
clear = np.array([r["clearance"] for r in results])
motion_ratio = np.gradient(d_damp, z_w)

# ==============================================================================
# 3. ROLL DYNAMICS SIMULATION (WITHOUT vs WITH 22mm ANTI-ROLL BAR)
# ==============================================================================
# Vehicle parameters
m_front = 800.0       # Front axle sprung mass (kg)
h_cg = 520.0          # CG height above ground (mm)
T_f = 1560.0          # Front track (mm) -> 1.56 m
k_spring = 55.0       # Coilover spring rate (N/mm) -> 55 N/mm
mr_0 = np.interp(0.0, z_w, motion_ratio)
k_wheel = k_spring * (mr_0 ** 2)  # Wheel rate (N/mm)

# Front roll stiffness from springs alone (N*m/rad)
# K_roll_springs = 0.5 * k_wheel (N/m) * T_f^2 (m^2)
K_roll_springs = 0.5 * (k_wheel * 1000.0) * ((T_f / 1000.0) ** 2)

# Anti-roll bar (Ø22 mm solid 51CrV4 steel, G = 80 GPa)
G_steel = 80e9        # Pa
d_arb = 0.022         # m
J_arb = np.pi * (d_arb ** 4) / 32.0
L_torsion = 0.720     # m (effective torsion length between bends Y=-360..+360)
L_arm = 0.145         # m (effective lever arm X=-210..-65)
k_arb_torsion = G_steel * J_arb / L_torsion  # N*m/rad
# Wheel rate contribution at drop link Y=500 -> scaled to wheel Y=780
mr_arb = (500.0 / 780.0) * 1.0  # drop link at Y=500 on LCA
k_arb_wheel = (k_arb_torsion / (L_arm ** 2)) * (mr_arb ** 2)  # N/m at one wheel
K_roll_arb = 0.5 * k_arb_wheel * ((T_f / 1000.0) ** 2)        # N*m/rad (actually 0.5 * k_wheel_arb * T^2 -> wait: K_phi = 2 * (k_bar_wheel * (T/2)^2) = 0.5 * k_arb_wheel * T^2, wait: each wheel sees k_arb_wheel? No, in roll, bar twists by 2*theta_wheel, so F_wheel = k_arb_wheel_roll * delta_z, K_roll_arb = 0.5 * (2*k_arb_wheel) * T^2? Let's compute directly: dZ = (T/2)*phi -> theta_arm = (dZ * 500/780) / L_arm -> total twist = 2*theta_arm -> Torque = k_arb_torsion * 2*theta_arm -> F_link = Torque / L_arm -> F_wheel = F_link * (500/780) -> M_roll = F_wheel * T)
K_roll_arb_exact = k_arb_torsion * (2.0 * (500.0 / 780.0) * (T_f / 2000.0) / L_arm) * (500.0 / 780.0) * (T_f / 1000.0) / L_arm
# Note: factor of 1/2? Let's check: M_roll = 2 * F_wheel * (T/2) = F_wheel * T.
# With phi=1 rad: dZ = T/2 = 0.78 m. dZ_link = 0.78 * (500/780) = 0.50 m. theta_arm = 0.50 / 0.145 = 3.448 rad.
# Total twist = 2 * 3.448 = 6.897 rad. T_bar = k_arb_torsion * 6.897. F_link = T_bar / 0.145.
# F_wheel = F_link * (500/780). M_roll = F_wheel * T_f = k_arb_torsion * 2 * ((500/780)*(T/2)/L_arm)^2 * 2?
# Wait: M_roll = F_wheel * T = [k_arb_torsion * 2 * ((500/780)*(T/2)/L_arm) / L_arm * (500/780)] * T. That's exact!

ay_g = np.linspace(0.0, 1.0, 51)
z_rc_static = np.interp(0.0, z_w, z_rc)
h_roll_arm = (h_cg - z_rc_static) / 1000.0  # m
M_roll = m_front * (ay_g * 9.81) * h_roll_arm  # N*m

phi_no_arb_deg   = np.degrees(M_roll / K_roll_springs)
phi_with_arb_deg = np.degrees(M_roll / (K_roll_springs + K_roll_arb_exact))

# Outer tire camber in cornering: +phi (body roll) + camber_gain(z_bump)
z_bump_no_arb   = (T_f / 2.0) * np.radians(phi_no_arb_deg)
z_bump_with_arb = (T_f / 2.0) * np.radians(phi_with_arb_deg)
camber_ext_no_arb   = phi_no_arb_deg   + np.interp(z_bump_no_arb, z_w, camber)
camber_ext_with_arb = phi_with_arb_deg + np.interp(z_bump_with_arb, z_w, camber)

# ==============================================================================
# 4. PRINT NUMERICAL SUMMARY
# ==============================================================================
print(f"Static Motion Ratio: {mr_0:.3f}")
print(f"Static Wheel Rate (springs): {k_wheel:.2f} N/mm")
print(f"Static Roll Center Height: {z_rc_static:.1f} mm above ground")
print(f"Camber at +50mm bump: {np.interp(50.0, z_w, camber):.2f} deg")
print(f"Camber at -50mm rebound: {np.interp(-50.0, z_w, camber):.2f} deg")
print(f"Max Track Scrub (+/-70mm): {np.max(np.abs(scrub)):.2f} mm")
print(f"Min Coilover-to-UCA Clearance (+/-70mm): {np.min(clear):.2f} mm")
print(f"Front Roll Stiffness (Springs only): {K_roll_springs/1000:.2f} kN*m/rad")
print(f"Front Roll Stiffness (ARB Ø22mm):    {K_roll_arb_exact/1000:.2f} kN*m/rad")
print(f"Total Front Roll Stiffness:          {(K_roll_springs+K_roll_arb_exact)/1000:.2f} kN*m/rad")
print(f"Roll Angle at 0.8g (No ARB):   {np.interp(0.8, ay_g, phi_no_arb_deg):.2f} deg")
print(f"Roll Angle at 0.8g (With ARB): {np.interp(0.8, ay_g, phi_with_arb_deg):.2f} deg")
roll_red = (1.0 - np.interp(0.8, ay_g, phi_with_arb_deg)/np.interp(0.8, ay_g, phi_no_arb_deg)) * 100.0
print(f"Roll Reduction with ARB: {roll_red:.1f} %")
print(f"Outer Tire Camber at 0.8g (No ARB):   {np.interp(0.8, ay_g, camber_ext_no_arb):+.2f} deg")
print(f"Outer Tire Camber at 0.8g (With ARB): {np.interp(0.8, ay_g, camber_ext_with_arb):+.2f} deg")

# ==============================================================================
# 5. PLOTS
# ==============================================================================
plt.style.use('seaborn-v0_8-darkgrid')
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Simulation Cinématique 3D — Double Wishbone SLA (Débattement ±70 mm)", fontsize=14, fontweight='bold')

axs[0, 0].plot(z_w, camber, 'b-', lw=2.2)
axs[0, 0].axhline(0, color='k', ls='--', lw=0.8)
axs[0, 0].axvline(0, color='k', ls='--', lw=0.8)
axs[0, 0].set_title("Gain de carrossage vs Débattement")
axs[0, 0].set_xlabel("Débattement roue Z (mm)  [+ Compression / - Détente]")
axs[0, 0].set_ylabel("Carrossage (°)")

axs[0, 1].plot(z_w, scrub, 'g-', lw=2.2)
axs[0, 1].axvline(0, color='k', ls='--', lw=0.8)
axs[0, 1].set_title("Variation de demi-voie (Track Scrub)")
axs[0, 1].set_xlabel("Débattement roue Z (mm)")
axs[0, 1].set_ylabel("Déplacement latéral ΔY (mm)")

axs[1, 0].plot(z_w, z_rc, 'm-', lw=2.2)
axs[1, 0].axvline(0, color='k', ls='--', lw=0.8)
axs[1, 0].set_title("Hauteur du Centre de Roulis (vs Sol)")
axs[1, 0].set_xlabel("Débattement roue Z (mm)")
axs[1, 0].set_ylabel("Z_RC au-dessus du sol (mm)")

axs[1, 1].plot(z_w, motion_ratio, 'r-', lw=2.2, label="Motion Ratio (dL/dZ)")
ax2 = axs[1, 1].twinx()
ax2.plot(z_w, clear, 'c--', lw=2.0, label="Jeu Ressort/Triangle sup. (mm)")
axs[1, 1].set_title("Ratio d'amortisseur & Jeu fonctionnel")
axs[1, 1].set_xlabel("Débattement roue Z (mm)")
axs[1, 1].set_ylabel("Motion Ratio", color='r')
ax2.set_ylabel("Jeu minimal (mm)", color='c')

plt.tight_layout()
plt.savefig(r"c:\Users\Administrator\Desktop\AI_Projet\suspension\screenshots\simulation_kinematics_bump.png", dpi=180)
plt.close()

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
fig2.suptitle("Simulation Dynamique de Roulis en Virage (0 à 1.0 g) — Effet Barre Stabilisatrice Ø22 mm", fontsize=13, fontweight='bold')

ax1.plot(ay_g, phi_no_arb_deg, 'r--', lw=2.2, label="Sans barre stabilisatrice")
ax1.plot(ay_g, phi_with_arb_deg, 'b-', lw=2.5, label="Avec barre stab. Ø22 mm")
ax1.set_title("Angle de roulis châssis vs Accélération latérale")
ax1.set_xlabel("Accélération latérale a_y (g)")
ax1.set_ylabel("Angle de roulis φ (°)")
ax1.legend()

ax2.plot(ay_g, camber_ext_no_arb, 'r--', lw=2.2, label="Sans barre stab. (perte d'appui)")
ax2.plot(ay_g, camber_ext_with_arb, 'b-', lw=2.5, label="Avec barre stab. Ø22 mm")
ax2.axhline(0, color='k', ls=':', lw=1.0)
ax2.set_title("Carrossage absolu du pneu extérieur en virage")
ax2.set_xlabel("Accélération latérale a_y (g)")
ax2.set_ylabel("Carrossage pneu ext. (°)")
ax2.legend()

plt.tight_layout()
plt.savefig(r"c:\Users\Administrator\Desktop\AI_Projet\suspension\screenshots\simulation_roll_dynamics.png", dpi=180)
plt.close()
print("Saved plots successfully!")
