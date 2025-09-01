import numpy as np
from scipy.integrate import solve_ivp

# Parameters (replace with actual values from attachments 3 & 4)
# masses
m_float = 4866.0       # kg, mass of the float
m_slider = 2433.0      # kg, mass of internal oscillating weight

# hydrodynamic coefficients (added mass, radiation damping, hydrostatic stiffness)
added_mass = 1000.0    # kg, placeholder value
radiation_damping = 8890.7  # N*s/m, from attachment 4
rho = 1025.0           # kg/m^3, seawater density
g = 9.81               # m/s^2
float_radius = 1.0     # m
float_area = np.pi * float_radius**2
hydrostatic_stiffness = rho * g * float_area  # N/m

# PTO parameters
spring_k = 80000.0     # N/m, spring stiffness
pto_damping = 250000.0 # N*s/m, linear damping in PTO

# Excitation force: F0 cos(omega t)
F0 = 1e5               # N, wave excitation amplitude (placeholder)
omega = 1.4005         # rad/s, wave frequency from problem statement


def wec_ode(t, x):
    """State derivatives for the two-body heaving WEC.

    x = [z_f, z_f_dot, z_s, z_s_dot]
    """
    z_f, z_f_dot, z_s, z_s_dot = x

    # PTO force (acts on float and slider in opposite directions)
    F_pto = spring_k * (z_f - z_s) + pto_damping * (z_f_dot - z_s_dot)

    # Wave excitation force
    F_exc = F0 * np.cos(omega * t)

    # Float dynamics (with added mass and radiation damping)
    z_f_ddot = (
        F_exc - radiation_damping * z_f_dot - hydrostatic_stiffness * z_f - F_pto
    ) / (m_float + added_mass)

    # Slider dynamics (only PTO force)
    z_s_ddot = F_pto / m_slider

    return [z_f_dot, z_f_ddot, z_s_dot, z_s_ddot]


# Simulation settings
t_span = (0.0, 40.0)  # seconds
step = 0.2
initial_state = [0.0, 0.0, 0.0, 0.0]

t_eval = np.arange(t_span[0], t_span[1] + step, step)

solution = solve_ivp(wec_ode, t_span, initial_state, t_eval=t_eval, method="RK45")

# Compute instantaneous PTO power and its average
z_f = solution.y[0]
z_f_dot = solution.y[1]
z_s = solution.y[2]
z_s_dot = solution.y[3]
F_pto_series = spring_k * (z_f - z_s) + pto_damping * (z_f_dot - z_s_dot)
relative_velocity = z_f_dot - z_s_dot
power_series = F_pto_series * relative_velocity
average_power = np.mean(power_series)

print(f"Average PTO power over {t_span[1]} s: {average_power:.2f} W")
