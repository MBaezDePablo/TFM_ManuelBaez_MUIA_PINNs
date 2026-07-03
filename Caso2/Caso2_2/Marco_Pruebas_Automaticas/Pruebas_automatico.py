import os
import time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')          # ← debe ir ANTES de importar pyplot
import matplotlib.pyplot as plt
import scipy.optimize
from scipy.interpolate import griddata

# ── SEMILLA GLOBAL (reproducibilidad) ──────────────────────────────────────────
SEED = 3
np.random.seed(SEED)
tf.random.set_seed(SEED)
# ───────────────────────────────────────────────────────────────────────────────

# ==============================================================================
# PANEL DE CONTROL DE PRUEBAS (Modifica estos 5 valores)
# ==============================================================================
ESCALADO      = int(os.environ.get("ESCALADO",      2))  # 1: U0 = DeltaP*a/mu  |  2: U0 = 0.1m
ENTRENAMIENTO = int(os.environ.get("ENTRENAMIENTO", 1))  # 1: Todas las fases con PDE=1 | 2: PDE=0 en Fase 1 | 3: F3 con wobs=1
CAMARA        = int(os.environ.get("CAMARA",        1))  # 1 (z0/L)=(4km/8km), 2 (10km/35km), 3 (10km/15km), 4 (2km/6km)
SAMPLING      = int(os.environ.get("SAMPLING",      1))  # 1: Base | 2: Base x8 | 3: Log-Radial Base | 4: Log-Radial x8
LBFGS         = int(os.environ.get("LBFGS",         1))  # 1: Desactivado | 2: Activado (Tras Adam)

# ------------------------------------------------------------------------------
# 0. CREACIÓN DEL ENTORNO Y CARPETA DE GUARDADO
# ------------------------------------------------------------------------------
# Nombre codificado: abcde
codigo_prueba = f"{ESCALADO}{ENTRENAMIENTO}{CAMARA}{SAMPLING}{LBFGS}"
folder_name = f"prueba_{codigo_prueba}"
os.makedirs(folder_name, exist_ok=True)
print(f"[*] Entorno inicializado. Los resultados se guardarán en: {folder_name}/")

def guardar_figura(nombre):
    """Función auxiliar para guardar las figuras en alta calidad."""
    plt.savefig(f"{folder_name}/{nombre}.png", bbox_inches='tight', dpi=150)  

# ==============================================================================
# 1. PARÁMETROS FÍSICOS Y CONFIGURACIÓN SEGÚN "CÁMARA"
# ==============================================================================
mu = 3e10
lmbda = 3e10
nu = 0.25
beta = lmbda / mu
DeltaP = 80e6     

# Configuración de geometría, archivos y radio según opción elegida
if CAMARA == 1:
    L_val, z0_val = 8000.0, 4000.0
    a = 1000.0
    file_ux, file_uz = 'ux_L8km_DeltaP80MPa_Zo4km.txt', 'uz_L8km_DeltaP80MPa_Zo4km.txt'
elif CAMARA == 2:
    L_val, z0_val = 35000.0, 10000.0
    a = 1000.0
    file_ux, file_uz = 'ux_L35km_DeltaP80MPa_Zo10km.txt', 'uz_L35km_DeltaP80MPa_Zo10km.txt'
elif CAMARA == 3:
    L_val, z0_val = 15000.0, 10000.0
    a = 1000.0
    file_ux, file_uz = 'ux_L15km_DeltaP80MPa_Zo10km.txt', 'uz_L15km_DeltaP80MPa_Zo10km.txt'
elif CAMARA == 4:
    L_val, z0_val = 6000.0, 2000.0
    a = 500.0  # <--- Corregido: Radio reducido para cámara superficial
    file_ux, file_uz = 'ux_L6km_DeltaP80MPa_Zo2km.txt', 'uz_L6km_DeltaP80MPa_Zo2km.txt'
# Constantes en TensorFlow
L = tf.constant(L_val, dtype=tf.float32)
z0 = tf.constant(z0_val, dtype=tf.float32)

# ==============================================================================
# 2. ESCALADOS SEGÚN "ESCALADO"
# ==============================================================================
if ESCALADO == 1:
    u0_calc = (DeltaP * a) / mu
    U0 = tf.constant(u0_calc, dtype=tf.float32)
elif ESCALADO == 2:
    U0 = tf.constant(0.1, dtype=tf.float32)

S0 = tf.constant(DeltaP, dtype=tf.float32) 

def scale_r(r): return r / L
def unscale_r(r_scaled): return r_scaled * L
def scale_z(z): return z / L
def unscale_z(z_scaled): return z_scaled * L
def scale_u(u): return u / U0
def unscale_u(u_scaled): return u_scaled * U0

# ==============================================================================
# 3. MUESTREO (GENERACIÓN DE PUNTOS) SEGÚN "SAMPLING"
# ==============================================================================
N_int_base, N_surf_base, N_cav_base = 5000, 500, 1000

# Multiplicador x8
if SAMPLING in [2, 4]:
    N_int, N_surf, N_cav = N_int_base * 8, N_surf_base * 8, N_cav_base * 8
else:
    N_int, N_surf, N_cav = N_int_base, N_surf_base, N_cav_base

# Superficie y Cavidad
r_surf = np.random.uniform(1e-6, L_val, N_surf)
z_surf = np.zeros(N_surf)

theta_cav = np.random.uniform(-np.pi/2, np.pi/2, N_cav)
r_cav = a * np.cos(theta_cav)
z_cav = z0_val + a * np.sin(theta_cav)

# Interior (Uniforme vs Logarítmico)
if SAMPLING in [1, 2]:
    r_int = np.random.uniform(0, L_val, N_int)
    z_int = np.random.uniform(0, L_val, N_int)
    dist = np.sqrt(r_int**2 + (z_int - z0_val)**2)
    mask = dist > a
    r_int = r_int[mask]
    z_int = z_int[mask]
elif SAMPLING in [3, 4]:
    r_i, z_i = [], []
    while len(r_i) < N_int:
        # Distribución logarítmica de la distancia radial a la fuente
        d = np.exp(np.random.uniform(np.log(a), np.log(L_val * 1.5), N_int))
        theta = np.random.uniform(-np.pi/2, np.pi/2, N_int)
        r_cand = np.abs(d * np.cos(theta))
        z_cand = z0_val + d * np.sin(theta)
        
        # Filtros: dentro del dominio y fuera de la cavidad
        valido = (r_cand >= 0) & (r_cand <= L_val) & (z_cand >= 0) & (z_cand <= L_val)
        valido = valido & (np.sqrt(r_cand**2 + (z_cand - z0_val)**2) >= a)
        r_i.extend(r_cand[valido])
        z_i.extend(z_cand[valido])
        
    r_int = np.array(r_i[:N_int])
    z_int = np.array(z_i[:N_int])

# Empaquetado de Tensores
X_int = tf.concat([scale_r(tf.cast(r_int[:, None], tf.float32)), scale_z(tf.cast(z_int[:, None], tf.float32))], axis=1)
X_surf = tf.concat([scale_r(tf.cast(r_surf[:, None], tf.float32)), scale_z(tf.cast(z_surf[:, None], tf.float32))], axis=1)
X_cav = tf.concat([scale_r(tf.cast(r_cav[:, None], tf.float32)), scale_z(tf.cast(z_cav[:, None], tf.float32))], axis=1)

# Datos Observación (GPS analítico)
def analytic_disp(r, z, z0_prof):
    A = (1.0 - nu) * (DeltaP * tf.pow(a, 3.0)) / mu
    R2 = tf.pow(r, 2.0) + tf.pow(z0_prof, 2.0)
    R = tf.sqrt(R2)
    R3 = tf.pow(R, 3.0)
    t1 = (1.0 + nu) / (2.0 * (7.0 - 5.0 * nu))
    t2 = (15.0 * (2.0 - nu) / (4.0 * (7.0 - 5.0 * nu))) * (tf.pow(z0_prof, 2.0) / R2)
    corr = 1.0 - tf.pow(a / z0_prof, 3.0) * (t1 - t2)
    u_r = A * (r / R3) * corr
    u_z = A * (-z0_prof / R3) * corr
    return u_r, u_z

r_obs_phys = tf.linspace(1e-6, L_val, 20)[:, None]
z_obs_phys = tf.zeros_like(r_obs_phys)
ur_obs_exact, uz_obs_exact = analytic_disp(tf.cast(r_obs_phys, tf.float32), tf.cast(z_obs_phys, tf.float32), z0)

X_obs = tf.concat([scale_r(tf.cast(r_obs_phys, tf.float32)), scale_z(tf.cast(z_obs_phys, tf.float32))], axis=1)
u_r_obs = scale_u(ur_obs_exact)
u_z_obs = scale_u(uz_obs_exact)

# ==============================================================================
# 9. EXPORTACIÓN DE GRÁFICA DE MUESTREO
# ==============================================================================
print("\n[*] Generando gráficas y guardando en carpeta...")

# ------------------------------------------------------------------------------
# FIGURA 0: COMPROBACIÓN DEL DOMINIO Y DISTRIBUCIÓN DE PUNTOS (MUESTREO)
# ------------------------------------------------------------------------------
plt.figure(figsize=(10, 8))
plt.scatter(unscale_r(X_int[:, 0]).numpy(), unscale_z(X_int[:, 1]).numpy(), 
            s=0.5, alpha=0.3, label='Dominio Elástico (PDE)')
plt.scatter(unscale_r(X_cav[:, 0]).numpy(), unscale_z(X_cav[:, 1]).numpy(), 
            s=5, c='r', label='Frontera de Presión (Cavidad)')
plt.scatter(unscale_r(X_obs[:, 0]).numpy(), unscale_z(X_obs[:, 1]).numpy(), 
            s=30, c='k', marker='v', label='Estaciones GPS')

plt.gca().invert_yaxis()
plt.axis('equal')
plt.title(f"Distribución Geométrica del Muestreo - Prueba [{codigo_prueba}]", fontsize=12, weight='bold')
plt.xlabel("Radio [m]")
plt.ylabel("Profundidad [m]")
plt.legend(loc='lower right', frameon=True, shadow=True)
plt.grid(True, alpha=0.15)
# Guardar automáticamente en la carpeta correspondiente
guardar_figura("00_comprobacion_muestreo")
plt.close()

# ==============================================================================
# 4. RED NEURONAL (Versión Libre / Soft Constraints)
# ==============================================================================
initializer = tf.keras.initializers.GlorotUniform()
inputs = tf.keras.Input(shape=(2,), name="input_coords")
x = inputs
for i in range(8):  
    x = tf.keras.layers.Dense(40, activation="tanh", kernel_initializer=initializer, name=f"layer_{i}")(x)
outputs = tf.keras.layers.Dense(6, kernel_initializer=initializer, name="output_layer")(x)

model = tf.keras.Model(inputs=inputs, outputs=outputs, name="PINN_Free")
model.summary()
# ==============================================================================
# 5. FUNCIONES DE RESIDUOS (Física)
# ==============================================================================
@tf.function
def pde_residual(X):
    r, z = X[:, 0:1], X[:, 1:2]
    with tf.GradientTape(persistent=True) as tape:
        tape.watch([r, z])
        out = model(tf.concat([r, z], axis=1))
        ur, uz = out[:, 0:1], out[:, 1:2]
        srr, stt, szz, srz = out[:, 2:3], out[:, 3:4], out[:, 4:5], out[:, 5:6]

        ur_r, ur_z = tape.gradient(ur, r), tape.gradient(ur, z)
        uz_r, uz_z = tape.gradient(uz, r), tape.gradient(uz, z)
        srr_r = tape.gradient(srr, r)
        srz_z, srz_r = tape.gradient(srz, z), tape.gradient(srz, r)
        szz_z = tape.gradient(szz, z)
    del tape

    factor = (mu * U0) / (L * S0)
    eps_rr = ur_r
    eps_zz = uz_z
    eps_rz = 0.5 * (ur_z + uz_r)
    eps_tt = ur / (r + 1e-8)  # Evitar singularidad en el eje
    trace = eps_rr + eps_tt + eps_zz

    res_srr = srr - factor * (beta * trace + 2.0 * eps_rr)
    res_stt = stt - factor * (beta * trace + 2.0 * eps_tt)
    res_szz = szz - factor * (beta * trace + 2.0 * eps_zz)
    res_srz = srz - factor * (2.0 * eps_rz)

    res_eq_r = srr_r + srz_z + (srr - stt) / (r + 1e-8)
    res_eq_z = srz_r + szz_z + srz / (r + 1e-8)

    # Multiplicamos por r para estabilidad cerca del eje de simetría
    res_eq_r = res_eq_r * r
    res_eq_z = res_eq_z * r

    return res_srr, res_stt, res_szz, res_srz, res_eq_r, res_eq_z

def bc_z0_residual(X_bc):
    out = model(X_bc)
    return out[:, 4:5], out[:, 5:6]  # szz, srz

def cavity_bc_residual(X_c, z0_tf):
    out = model(X_c)
    srr, szz, srz = out[:, 2:3], out[:, 4:5], out[:, 5:6]
    dr = X_c[:, 0:1]
    dz = X_c[:, 1:2] - (z0_tf / L)
    P_norm = tf.cast(DeltaP, tf.float32) / S0
    res_traction_r = (srr * dr + srz * dz) + P_norm * dr
    res_traction_z = (srz * dr + szz * dz) + P_norm * dz
    return res_traction_r, res_traction_z

# ==============================================================================
# 6. CONFIGURACIÓN DE FASES SEGÚN "ENTRENAMIENTO"
# ==============================================================================
# Formato: ("Nombre", epocas, [w_pde, w_surf, w_cav, w_obs])
if ENTRENAMIENTO == 1:
    fases = [("FASE 1: Solo Cav", 5000, [1.0, 1.0, 50.0, 0.0]),
             ("FASE 2: Cav + Surf", 7000, [1.0, 1.0, 50.0, 0.0]),
             ("FASE 3: PDE Full", 10000, [1.0, 1.0, 50.0, 0.0])]
elif ENTRENAMIENTO == 2:
    fases = [("FASE 1: Solo Cav", 5000, [0.0, 1.0, 50.0, 0.0]),
             ("FASE 2: Cav + Surf", 7000, [1.0, 1.0, 50.0, 0.0]),
             ("FASE 3: PDE Full", 10000, [1.0, 1.0, 50.0, 0.0])]
elif ENTRENAMIENTO == 3:
    fases = [("FASE 1: Solo Cav", 5000, [1.0, 1.0, 50.0, 0.0]),
             ("FASE 2: Cav + Surf", 7000, [1.0, 1.0, 50.0, 0.0]),
             ("FASE 3: PDE Full (GPS)", 10000, [1.0, 1.0, 50.0, 1.0])]

# Variables de peso dinámicas
w_pde_var = tf.Variable(0.0, dtype=tf.float32)
w_surf_var = tf.Variable(0.0, dtype=tf.float32)
w_cav_var = tf.Variable(0.0, dtype=tf.float32)
w_obs_var = tf.Variable(0.0, dtype=tf.float32)

optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0)

@tf.function
def train_step():
    with tf.GradientTape() as tape:
        # 1. PDE
        res_srr, res_stt, res_szz, res_srz, res_eq_r, res_eq_z = pde_residual(X_int)
        l_pde = tf.reduce_mean(tf.square(res_srr) + tf.square(res_stt) + 
                               tf.square(res_szz) + tf.square(res_srz) + 
                               tf.square(res_eq_r) + tf.square(res_eq_z))

        # 2. Observaciones
        u_pred_obs = model(X_obs)
        l_obs = tf.reduce_mean(tf.square(u_pred_obs[:, 0:1] - u_r_obs) + 
                               tf.square(u_pred_obs[:, 1:2] - u_z_obs))

        # 3. Superficie Libre
        bc_n, bc_s = bc_z0_residual(X_surf)
        l_surf = tf.reduce_mean(tf.square(bc_n) + tf.square(bc_s))

        # 4. Cavidad
        res_cav1, res_cav2 = cavity_bc_residual(X_cav, z0)
        l_cav = tf.reduce_mean(tf.square(res_cav1) + tf.square(res_cav2)) 

        # Pérdida total usando los pesos dinámicos
        loss_total = (w_pde_var * l_pde + w_obs_var * l_obs + 
                      w_surf_var * l_surf + w_cav_var * l_cav)

    grads = tape.gradient(loss_total, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss_total, l_pde, l_obs, l_surf, l_cav

# ==============================================================================
# 7. BUCLE DE ENTRENAMIENTO ADAM CON CRONÓMETRO Y REGISTRO EN TXT
# ==============================================================================
history = {'total': [], 'pde': [], 'obs': [], 'surf': [], 'cav': []}
epoca_global = 0
log_lines = []

def print_log(msg=""):
    """Imprime en la consola de Jupyter y guarda el texto para el archivo .txt"""
    print(msg)
    log_lines.append(str(msg) + "\n")

print_log("Iniciando entrenamiento por fases...")
print_log("-" * 105)

# --- INICIO CRONÓMETRO ---
start_time = time.time()

for nombre, epocas_fase, pesos in fases:
    w_pde_var.assign(pesos[0])
    w_surf_var.assign(pesos[1])
    w_cav_var.assign(pesos[2])
    w_obs_var.assign(pesos[3])
    
    print_log(f"\n>>> {nombre}")
    print_log(f"{'Época':<8} | {'Total':<10} | {'PDE':<10} | {'Obs':<10} | {'Surf':<10} | {'Cav':<10}")
    print_log("-" * 105)
    
    for epoch in range(epocas_fase + 1):
        ltot, lpde, lobs, lsurf, lcav = train_step()
        
        # Guardar historial cada 100 épocas
        if epoch % 100 == 0:
            history['total'].append(ltot.numpy())
            history['pde'].append(lpde.numpy())
            history['obs'].append(lobs.numpy())
            history['surf'].append(lsurf.numpy())
            history['cav'].append(lcav.numpy())
            
        if epoch % 500 == 0:
            print_log(f"{epoch:<8d} | {ltot.numpy():.4e} | {lpde.numpy():.4e} | {lobs.numpy():.4e} | "
                      f"{lsurf.numpy():.4e} | {lcav.numpy():.4e}")
        
        if epoch < epocas_fase:
            epoca_global += 1

# --- FIN CRONÓMETRO ---
end_time = time.time()
elapsed_time = end_time - start_time

print_log("\nEntrenamiento con Adam completado.")

# ==============================================================================
# 8. OPTIMIZADOR L-BFGS (INTEGRADO CON REPORTE Y MULTI-PÉRDIDA)
# ==============================================================================
lbfgs_history = {'total': [], 'pde': [], 'obs': [], 'surf': [], 'cav': []}

if LBFGS == 2:
    print_log("\n" + "="*70)
    print_log("[*] INICIANDO REFINAMIENTO L-BFGS (Scipy Backend)...")
    print_log("="*70)

    
    _, _, _, _, reqr, reqz = pde_residual(X_int)
    residuo = tf.sqrt(tf.square(reqr) + tf.square(reqz)).numpy().flatten()
    prob = residuo / residuo.sum()
    idx = np.random.choice(X_int.shape[0], size=X_int.shape[0], replace=True, p=prob)
    X_int = tf.gather(X_int, idx)

    
    w_obs_var.assign(0.0)

    def get_weights(): 
        return np.concatenate([w.numpy().flatten() for w in model.trainable_variables])
        
    def set_weights(w_flat):
        shapes = [w.shape for w in model.trainable_variables]
        split_pts = np.cumsum([np.prod(s) for s in shapes])[:-1]
        w_split = np.split(w_flat, split_pts)
        for w_var, w_val in zip(model.trainable_variables, w_split):
            w_var.assign(tf.reshape(w_val, w_var.shape))

    @tf.function
    def lbfgs_loss_and_grads():
        with tf.GradientTape() as tape:
            r1, r2, r3, r4, r5, r6 = pde_residual(X_int)
            l_pde = tf.reduce_mean(r1**2 + r2**2 + r3**2 + r4**2 + r5**2 + r6**2)
            u_obs = model(X_obs)
            l_obs = tf.reduce_mean((u_obs[:,0:1] - u_r_obs)**2 + (u_obs[:,1:2] - u_z_obs)**2)
            bcn, bcs = bc_z0_residual(X_surf)
            l_surf = tf.reduce_mean(bcn**2 + bcs**2)
            rc1, rc2 = cavity_bc_residual(X_cav, z0)
            l_cav = tf.reduce_mean(rc1**2 + rc2**2)
            loss = w_pde_var * l_pde + w_obs_var * l_obs + w_surf_var * l_surf + w_cav_var * l_cav
        grads = tape.gradient(loss, model.trainable_variables)
        grads_flat = tf.concat([tf.reshape(g, [-1]) for g in grads], axis=0)
        return loss, l_pde, l_obs, l_surf, l_cav, grads_flat

    def loss_fn(w_flat):
        set_weights(w_flat)
        loss, lpde, lobs, lsurf, lcav, grads = lbfgs_loss_and_grads()
        l_val = loss.numpy().astype(np.float64)
        
        lbfgs_history['total'].append(l_val)
        lbfgs_history['pde'].append(lpde.numpy())
        lbfgs_history['obs'].append(lobs.numpy())
        lbfgs_history['surf'].append(lsurf.numpy())
        lbfgs_history['cav'].append(lcav.numpy())
        
        iter_actual = len(lbfgs_history['total'])
        if iter_actual % 100 == 0:
            print_log(f"L-BFGS Iter {iter_actual:05d} | Total Loss: {l_val:.4e} | PDE: {lpde.numpy():.4e}")
            
        return l_val, grads.numpy().astype(np.float64)

    scipy.optimize.minimize(fun=loss_fn, x0=get_weights(), jac=True, method='L-BFGS-B', 
                            options={'maxiter': 3000, 'ftol': 1e-12, 'gtol': 1e-10})
    print_log("\nRefinamiento L-BFGS completado.")

# --- EXPORTAR RESUMEN FINAL DE METRICAS ---
print_log("\n" + "="*50)
print_log("             RESUMEN DEL ENTRENAMIENTO            ")
print_log("="*50)
print_log(f"Tiempo total de entrenamiento : {elapsed_time:.2f} segundos ({elapsed_time/60:.2f} minutos)")
print_log(f"Épocas totales Adam ejecutadas: {epoca_global}")
if LBFGS == 2:
    print_log(f"Iteraciones L-BFGS ejecutadas : {len(lbfgs_history['total'])}")
print_log("-" * 50)
print_log("ERRORES (PÉRDIDAS L2) FINALES:")
print_log(f"  - Residuos PDE (Interior)  : {history['pde'][-1]:.6e}" if LBFGS==1 else f"  - Residuos PDE (Interior)  : {lbfgs_history['pde'][-1]:.6e}")
print_log(f"  - Contorno Cavidad (Magma) : {history['cav'][-1]:.6e}" if LBFGS==1 else f"  - Contorno Cavidad (Magma) : {lbfgs_history['cav'][-1]:.6e}")
print_log(f"  - Superficie Libre (z=0)   : {history['surf'][-1]:.6e}" if LBFGS==1 else f"  - Superficie Libre (z=0)   : {lbfgs_history['surf'][-1]:.6e}")
print_log(f"  - Datos de Observación     : {history['obs'][-1]:.6e}" if LBFGS==1 else f"  - Datos de Observación     : {lbfgs_history['obs'][-1]:.6e}")
print_log("="*50)

# Escritura automática del fichero TXT
with open(f"{folder_name}/datos_de_entrenamiento.txt", "w", encoding="utf-8") as f:
    f.writelines(log_lines)
print(f"[*] Reporte de texto exportado correctamente en: {folder_name}/datos_de_entrenamiento.txt")

# ── GUARDADO DE PESOS ─────────────────────────────────────────────────────────
pesos_path = f"{folder_name}/pesos_{codigo_prueba}.weights.h5"
model.save_weights(pesos_path)
print(f"[✓] Pesos guardados en: {pesos_path}")

# ── REGISTRO EN RESUMEN GLOBAL ────────────────────────────────────────────────
hist_final = lbfgs_history if (LBFGS == 2 and len(lbfgs_history['total']) > 0) else history

resumen_path = "resumen_pruebas.txt"

# Escribir cabecera solo si el archivo no existe aún
if not os.path.exists(resumen_path):
    with open(resumen_path, "w", encoding="utf-8") as f:
        f.write(f"{'Prueba':<12} {'Tiempo_s':<12} {'Tiempo_min':<12} {'Lpde':<14} {'Lobs':<14} {'Lcav':<14} {'Lfreesurf':<14} {'Ltotal':<14}\n")

# Añadir fila de esta prueba
with open(resumen_path, "a", encoding="utf-8") as f:
    f.write(
        f"{codigo_prueba:<12} "
        f"{elapsed_time:<12.2f} "
        f"{elapsed_time/60:<12.2f} "
        f"{hist_final['pde'][-1]:<14.6e} "
        f"{hist_final['obs'][-1]:<14.6e} "
        f"{hist_final['cav'][-1]:<14.6e} "
        f"{hist_final['surf'][-1]:<14.6e} "
        f"{hist_final['total'][-1]:<14.6e}\n"
    )

# ==============================================================================
# 9. EXPORTACIÓN DE RESULTADOS VISUALES 
# ==============================================================================
print("\n[*] Generando gráficas y guardando en carpeta...")

# ------------------------------------------------------------------------------
# FIGURA 0: COMPROBACIÓN DEL DOMINIO Y DISTRIBUCIÓN DE PUNTOS
# ------------------------------------------------------------------------------
plt.figure(figsize=(10, 8))
plt.scatter(unscale_r(X_int[:,0]).numpy(), unscale_z(X_int[:,1]).numpy(), s=0.5, alpha=0.3, label='Dominio Elástico (PDE)')
plt.scatter(unscale_r(X_cav[:,0]).numpy(), unscale_z(X_cav[:,1]).numpy(), s=5, c='r', label='Frontera de Presión')
plt.scatter(unscale_r(X_obs[:,0]).numpy(), unscale_z(X_obs[:,1]).numpy(), s=30, c='k', marker='v', label='Estaciones GPS')
plt.gca().invert_yaxis()
plt.axis('equal')
plt.title(f"Dominio de Entrenamiento: Cavidad Excluida - Prueba [{codigo_prueba}]")
plt.xlabel("Radio [m]"); plt.ylabel("Profundidad [m]")
plt.legend(loc='lower right', frameon=True, shadow=True)
plt.grid(True, alpha=0.15)
guardar_figura("00_comprobacion_muestreo")
plt.close()

# ------------------------------------------------------------------------------
# FIGURA 1: HISTORIAL DE EVOLUCIÓN DE PÉRDIDAS COMPLETA (FUSIONADA)
# ------------------------------------------------------------------------------
plt.figure(figsize=(12, 6))

# Eje X para el bloque Adam (puntos espaciados cada 100 épocas)
total_registros_adam = len(history['total'])
epochs_x = np.arange(total_registros_adam) * 100 

# Graficar componentes del entrenamiento con Adam
plt.semilogy(epochs_x, history['pde'], color='#1f77b4', alpha=0.7, label='PDE (Equilibrio) - Adam')
plt.semilogy(epochs_x, history['surf'], color='#ff7f0e', alpha=0.7, label='SURF (Superficie) - Adam')
plt.semilogy(epochs_x, history['cav'], color='#2ca02c', alpha=0.7, label='CAV (Cavidad) - Adam')
plt.semilogy(epochs_x, history['obs'], color='#9467bd', alpha=0.7, label='OBS (Observaciones) - Adam')
plt.semilogy(epochs_x, history['total'], 'k--', linewidth=1.5, label='TOTAL (Ponderada) - Adam')

# Inyección continua de curvas si se utilizó L-BFGS
if LBFGS == 2 and len(lbfgs_history['total']) > 0:
    # El eje X de L-BFGS arranca exactamente donde terminó Adam de forma lineal
    lbfgs_x = epoca_global + np.arange(len(lbfgs_history['total']))
    
    plt.semilogy(lbfgs_x, lbfgs_history['pde'], color='#1f77b4', linestyle=':', alpha=0.9)
    plt.semilogy(lbfgs_x, lbfgs_history['surf'], color='#ff7f0e', linestyle=':', alpha=0.9)
    plt.semilogy(lbfgs_x, lbfgs_history['cav'], color='#2ca02c', linestyle=':', alpha=0.9)
    plt.semilogy(lbfgs_x, lbfgs_history['obs'], color='#9467bd', linestyle=':', alpha=0.9)
    plt.semilogy(lbfgs_x, lbfgs_history['total'], color='red', linestyle='-', linewidth=1.8, label='TOTAL (L-BFGS)')

# --- DIBUJADO DINÁMICO DE HITOS Y LÍNEAS DE FASES ---
cum_epochs = 0
for i, (name, eps, _) in enumerate(fases):
    cum_epochs += eps
    plt.axvline(x=cum_epochs, color='gray', linestyle=':', alpha=0.6)
    
    # Calcular centro de la fase para colocar el texto estético
    centro_texto = cum_epochs - (eps / 2)
    plt.text(centro_texto, plt.ylim()[1] * 0.3, f"{name.split(':')[0]}\n(Adam)", 
             horizontalalignment='center', verticalalignment='top', fontsize=9, color='dimgray')

# Línea divisoria e hito final para L-BFGS si aplica
if LBFGS == 2:
    plt.axvline(x=epoca_global, color='darkred', linestyle='--', alpha=0.8)
    centro_lbfgs = epoca_global + (len(lbfgs_history['total']) / 2)
    plt.text(centro_lbfgs, plt.ylim()[1] * 0.3, "Refinamiento\nL-BFGS", 
             horizontalalignment='center', verticalalignment='top', fontsize=9, color='darkred', weight='bold')

plt.title(f"Evolución de Pérdidas: Entrenamiento Progresivo - Prueba [{codigo_prueba}]", fontsize=13, weight='bold')
plt.xlabel("Avance (Épocas Adam / Iteraciones L-BFGS)", fontsize=11)
plt.ylabel("MSE (Escala Logarítmica)", fontsize=11)
plt.legend(loc='lower left', frameon=True, shadow=True, fontsize=9, ncol=2)
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
guardar_figura("01_historial_loss")
plt.close()


# ==============================================================================
# 9. EVALUACIÓN DE MALLA GLOBAL Y POST-PROCESADO COMPLETO
# ==============================================================================
print("\n[*] Evaluando malla global y preparando visualizaciones avanzadas...")

# --- 1. CONFIGURACIÓN DE LA MALLA Y CARGA DE DATOS ---
try:
    ur_exact = np.loadtxt(file_ux, delimiter='\t')
    uz_exact = -np.loadtxt(file_uz, delimiter='\t')
    malla_valida = True
    N_pts = ur_exact.shape[0]
    print(f"[✓] Ficheros de referencia cargados correctamente. Resolución de malla: {N_pts}x{N_pts}")
except Exception as e:
    print(f"[!] No se encontraron los ficheros {file_ux} o {file_uz}. Omitiendo comparativas globales.")
    malla_valida = False
    N_pts = 200  # Resolución por defecto para predicción fluida si no hay archivos

# Generación de la grilla bidimensional física
r_vec = np.linspace(0.0, L_val, N_pts)
z_vec = np.linspace(0.0, L_val, N_pts)
R_g, Z_g = np.meshgrid(r_vec, z_vec)

# Escalado y aplanado para alimentar a la red por lotes (Evita desbordamiento de memoria)
X_eval_scaled = tf.concat([
    scale_r(R_g.flatten()[:, None].astype(np.float32)), 
    scale_z(Z_g.flatten()[:, None].astype(np.float32))
], axis=1)

# --- 2. INFERENCIA DE LA PINN EN BATCHES ---
batch_s = 50000
preds_lista = []
for i in range(0, X_eval_scaled.shape[0], batch_s):
    preds_lista.append(model(X_eval_scaled[i:i+batch_s], training=False).numpy())

preds_malla = np.vstack(preds_lista)

# Desescalado y reconstrucción de tensores a sus formas espaciales 2D originales
ur_pinn  = preds_malla[:, 0].reshape(N_pts, N_pts) * U0.numpy()
uz_pinn  = preds_malla[:, 1].reshape(N_pts, N_pts) * U0.numpy()
srr_pinn = preds_malla[:, 2].reshape(N_pts, N_pts) * S0.numpy()
stt_pinn = preds_malla[:, 3].reshape(N_pts, N_pts) * S0.numpy()
szz_pinn = preds_malla[:, 4].reshape(N_pts, N_pts) * S0.numpy()
srz_pinn = preds_malla[:, 5].reshape(N_pts, N_pts) * S0.numpy()

# --- 3. CÁLCULO DE ESFUERZOS EXACTOS (Diferencias Finitas sobre datos MATLAB) ---
if malla_valida:
    print("[*] Calculando tensores analíticos de referencia...")
    dr = r_vec[1] - r_vec[0]
    dz = z_vec[1] - z_vec[0]
    dur_dz, dur_dr = np.gradient(ur_exact, dz, dr, edge_order=2)
    duz_dz, duz_dr = np.gradient(uz_exact, dz, dr, edge_order=2)

    eth = np.zeros_like(ur_exact)
    eth[:, 1:] = ur_exact[:, 1:] / R_g[:, 1:]
    eth[:, 0]  = dur_dr[:, 0] # L'Hôpital en r=0

    trace_e = dur_dr + eth + duz_dz
    srr_exact = lmbda * trace_e + 2 * mu * dur_dr
    stt_exact = lmbda * trace_e + 2 * mu * eth
    szz_exact = lmbda * trace_e + 2 * mu * duz_dz
    srz_exact = 2 * mu * 0.5 * (dur_dz + duz_dr)

    # Enmascarar la cavidad interior (NaN) en las matrices de la PINN para comparar de forma justa
    mask_nan = np.isnan(ur_exact)
    for mat in [ur_pinn, uz_pinn, srr_pinn, stt_pinn, szz_pinn, srz_pinn]:
        mat[mask_nan] = np.nan

    # Residuos Directos Malla-Malla
    res_ur, res_uz = ur_pinn - ur_exact, uz_pinn - uz_exact
    res_srr, res_stt = srr_pinn - srr_exact, stt_pinn - stt_exact
    res_szz, res_srz = szz_pinn - szz_exact, srz_pinn - srz_exact


# ==============================================================================
# REPRESENTACIÓN GRÁFICA: MUESTRA EN PANTALLA Y EXPORTA A DISCO
# ==============================================================================

# ------------------------------------------------------------------------------
# FIGURA 2: CAMPOS DE DESPLAZAMIENTO 2D (PINN)
# ------------------------------------------------------------------------------
fig2, ax_fig2 = plt.subplots(1, 2, figsize=(14, 5))
for i, (data, title, col) in enumerate(zip([ur_pinn, uz_pinn], [r"PINN $u_r$ [m]", r"PINN $u_z$ [m]"], ['viridis', 'viridis'])):
    im = ax_fig2[i].contourf(R_g/1000.0, Z_g/1000.0, data, levels=50, cmap=col)
    plt.colorbar(im, ax=ax_fig2[i])
    ax_fig2[i].set_title(title)
    ax_fig2[i].set_xlabel("r [km]"); ax_fig2[i].set_ylabel("z [km]")
    ax_fig2[i].invert_yaxis()
plt.tight_layout()
guardar_figura("02_campos_desplazamiento")
plt.close()

# ------------------------------------------------------------------------------
# FIGURA 3: TENSOR DE ESFUERZOS 2D (PINN)
# ------------------------------------------------------------------------------
fig3, axes3 = plt.subplots(2, 2, figsize=(13, 10))
st_data = [(srr_pinn, r"$\sigma_{rr}$ (PINN) [Pa]"), (stt_pinn, r"$\sigma_{\theta\theta}$ (PINN) [Pa]"), 
           (szz_pinn, r"$\sigma_{zz}$ (PINN) [Pa]"), (srz_pinn, r"$\sigma_{rz}$ (PINN) [Pa]")]
for ax, (data, title) in zip(axes3.flat, st_data):
    lim = np.nanmax(np.abs(data)) if not np.all(np.isnan(data)) else 1.0
    im = ax.contourf(R_g/1000, Z_g/1000, data, levels=50, cmap='RdBu_r', vmin=-lim, vmax=lim)
    plt.colorbar(im, ax=ax)
    ax.set_title(title); ax.invert_yaxis()
    ax.set_xlabel("r [km]"); ax.set_ylabel("z [km]")
plt.tight_layout()
guardar_figura("03_tensor_esfuerzos_2d")
plt.close()

# ------------------------------------------------------------------------------
# EXTRA: EVALUACIÓN EN SUPERFICIE LIBRE (z=0) A ALTA RESOLUCIÓN (1D)
# ------------------------------------------------------------------------------
r_plot_phys = np.linspace(0.0, L_val, 400)
X_plot_scaled = tf.concat([
    scale_r(r_plot_phys[:, None].astype(np.float32)), 
    scale_z(np.zeros((400, 1)).astype(np.float32))
], axis=1)

out_pred = model(X_plot_scaled).numpy()
u_r_surf_pinn = out_pred[:, 0] * U0.numpy()
u_z_surf_pinn = out_pred[:, 1] * U0.numpy()
szz_surf_pinn = out_pred[:, 4] * S0.numpy()
srz_surf_pinn = out_pred[:, 5] * S0.numpy()

u_r_exact_surf, u_z_exact_surf = analytic_disp(tf.cast(r_plot_phys[:, None], tf.float32), 0.0, z0)
u_r_exact_surf = u_r_exact_surf.numpy().flatten()
u_z_exact_surf = u_z_exact_surf.numpy().flatten()
r_km = r_plot_phys / 1000.0

# ------------------------------------------------------------------------------
# FIGURA 4: COMPARACIÓN DESPLAZAMIENTOS EN SUPERFICIE (z=0) VS OBS
# ------------------------------------------------------------------------------
fig4, ax_fig4 = plt.subplots(1, 2, figsize=(15, 5))
# Radial u_r
ax_fig4[0].plot(r_km, u_r_exact_surf, 'k-', linewidth=3, label="Exacta (McTigue)")
ax_fig4[0].plot(r_km, u_r_surf_pinn, 'r--', linewidth=2, label="PINN")
ax_fig4[0].scatter(unscale_r(X_obs[:,0]).numpy()/1000, u_r_obs.numpy()*U0.numpy(), c="blue", s=25, alpha=0.6, label="Estaciones GPS")
ax_fig4[0].set_xlabel("r [km]"); ax_fig4[0].set_ylabel("$u_r$ [m]")
ax_fig4[0].set_title("Desplazamiento Radial en Superficie (z=0)"); ax_fig4[0].legend(); ax_fig4[0].grid(alpha=0.3)
# Vertical u_z
ax_fig4[1].plot(r_km, u_z_exact_surf, 'k-', linewidth=3, label="Exacta (McTigue)")
ax_fig4[1].plot(r_km, u_z_surf_pinn, 'g--', linewidth=2, label="PINN")
ax_fig4[1].scatter(unscale_r(X_obs[:,0]).numpy()/1000, u_z_obs.numpy()*U0.numpy(), c="blue", s=25, alpha=0.6, label="Estaciones GPS")
ax_fig4[1].set_xlabel("r [km]"); ax_fig4[1].set_ylabel("$u_z$ [m]")
ax_fig4[1].set_title("Desplazamiento Vertical en Superficie (z=0)"); ax_fig4[1].legend(); ax_fig4[1].grid(alpha=0.3)
plt.tight_layout()
guardar_figura("04_superficie_z0")
plt.close()

# ------------------------------------------------------------------------------
# FIGURA 5: RESIDUOS Y ERROR RELATIVO EN SUPERFICIE (1D)
# ------------------------------------------------------------------------------
fig5, ax_fig5 = plt.subplots(1, 2, figsize=(15, 5))
# Residuo Absoluto
ax_fig5[0].plot(r_km, u_r_surf_pinn - u_r_exact_surf, 'r-', label="Error $u_r$")
ax_fig5[0].plot(r_km, u_z_surf_pinn - u_z_exact_surf, 'g-', label="Error $u_z$")
ax_fig5[0].axhline(0, color='black', linestyle='--', alpha=0.5)
ax_fig5[0].set_title("Residuo Absoluto en Superficie (m)"); ax_fig5[0].set_xlabel("r [km]"); ax_fig5[0].legend(); ax_fig5[0].grid(alpha=0.3)
# Error Relativo Normalizado
rel_err_r = np.abs((u_r_surf_pinn - u_r_exact_surf) / (np.max(np.abs(u_r_exact_surf)) + 1e-12))
rel_err_z = np.abs((u_z_surf_pinn - u_z_exact_surf) / (np.max(np.abs(u_z_exact_surf)) + 1e-12))
ax_fig5[1].semilogy(r_km, rel_err_r, 'r-', label="$u_r$ Radial")
ax_fig5[1].semilogy(r_km, rel_err_z, 'g-', label="$u_z$ Vertical")
ax_fig5[1].set_title("Error Relativo Normalizado (Escala Log)"); ax_fig5[1].set_xlabel("r [km]"); ax_fig5[1].legend(); ax_fig5[1].grid(alpha=0.3)
plt.tight_layout()
guardar_figura("05_residuos_superficie_1d")
plt.close()

# ------------------------------------------------------------------------------
# FIGURA 6: CHEQUEO FÍSICO DE ESFUERZOS EN SUPERFICIE LIBRE (Condición de Contorno)
# ------------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(r_km, szz_surf_pinn, 'b-', label=r"Esfuerzo Normal $\sigma_{zz}$ (PINN)")
plt.plot(r_km, srz_surf_pinn, 'm-', label=r"Esfuerzo Cortante $\tau_{rz}$ (PINN)")
plt.axhline(0, color='black', lw=1.5, linestyle='--')
plt.xlabel("r [km]"); plt.ylabel("Esfuerzo Físico [Pa]")
plt.title("Validación de Esfuerzos en Contorno de Superficie Libre (Debe tender a 0)")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
guardar_figura("06_chequeo_esfuerzos_surf")
plt.close()

# ------------------------------------------------------------------------------
# FIGURA 7: MAPA DE CONTORNO INTERPOLADO DE RESIDUOS L2 DE LA PDE
# ------------------------------------------------------------------------------
_, _, _, _, reqr, reqz = pde_residual(X_int)
pde_res_pts = tf.sqrt(tf.square(reqr) + tf.square(reqz)).numpy()
r_int_phys = unscale_r(X_int[:, 0:1]).numpy().flatten()
z_int_phys = unscale_z(X_int[:, 1:2]).numpy().flatten()

from scipy.interpolate import griddata
ri = np.linspace(r_int_phys.min(), r_int_phys.max(), 200)
zi = np.linspace(z_int_phys.min(), z_int_phys.max(), 200)
ri_mesh, zi_mesh = np.meshgrid(ri, zi)
res_grid = griddata((r_int_phys, z_int_phys), pde_res_pts.flatten(), (ri_mesh, zi_mesh), method='linear')

plt.figure(figsize=(9, 6))
vmax_val = np.percentile(pde_res_pts, 95) if np.percentile(pde_res_pts, 95) != 0 else 1e-4
cp = plt.contourf(ri_mesh/1000, zi_mesh/1000, res_grid, levels=50, cmap='magma', vmin=0, vmax=vmax_val, extend='max')
plt.colorbar(cp, label="Residuo Mecánico L2 PDE")
plt.title("Distribución de Errores de Equilibrio Interno (PDE Interpolada)")
plt.xlabel("r [km]"); plt.ylabel("z [km]"); plt.gca().invert_yaxis()
# Pintar círculo de la cámara magmática para referencia física
circle = plt.Circle((0, z0_val/1000), a/1000, color='cyan', fill=False, linestyle='--', alpha=0.6, lw=1.5)
plt.gca().add_patch(circle)
plt.tight_layout()
guardar_figura("07_contorno_residuos_pde")
plt.close()

# ------------------------------------------------------------------------------
# FIGURA 8: RESIDUOS DE TRACCIÓN EN EL BORDE DE LA CAVIDAD (X_cav)
# ------------------------------------------------------------------------------
rc1, rc2 = cavity_bc_residual(X_cav, tf.constant(z0_val, dtype=tf.float32))
cav_res_pts = tf.sqrt(tf.square(rc1) + tf.square(rc2)).numpy()
r_cav_phys = unscale_r(X_cav[:, 0:1]).numpy()
z_cav_phys = unscale_z(X_cav[:, 1:2]).numpy()

plt.figure(figsize=(6, 5))
sc2 = plt.scatter(r_cav_phys/1000, z_cav_phys/1000, c=cav_res_pts, s=15, cmap='inferno')
plt.colorbar(sc2, label="Error de Tracción L2 (Pared)")
plt.title("Residuos de Presión Interna en la Cavidad Magmática ($X_{cav}$)")
plt.xlabel("r [km]"); plt.ylabel("z [km]"); plt.axis('equal'); plt.gca().invert_yaxis()
plt.tight_layout()
guardar_figura("08_residuos_cavidad")
plt.close()

# ------------------------------------------------------------------------------
# MATRICES DE COMPARACIÓN GLOBAL DE CUATRO COLUMNAS (Solo si MATLAB existe)
# ------------------------------------------------------------------------------
def plot_comparison_row(fig, row, total_rows, data_exact, data_pinn, data_res, title_var, unit):
    vmax = np.nanmax(np.abs(data_exact)) if not np.all(np.isnan(data_exact)) else 1.0
    vmin = -vmax
    
    # 1. Exacta
    ax1 = fig.add_subplot(total_rows, 4, row*4 + 1)
    im1 = ax1.contourf(R_g/1000, Z_g/1000, data_exact, levels=50, cmap='RdBu_r', vmin=vmin, vmax=vmax)
    plt.colorbar(im1, ax=ax1, label=unit); ax1.invert_yaxis(); ax1.set_title(f"Exacta | {title_var}")
    ax1.set_xlabel("r [km]"); ax1.set_ylabel("z [km]")
    
    # 2. PINN
    ax2 = fig.add_subplot(total_rows, 4, row*4 + 2)
    im2 = ax2.contourf(R_g/1000, Z_g/1000, data_pinn, levels=50, cmap='RdBu_r', vmin=vmin, vmax=vmax)
    plt.colorbar(im2, ax=ax2, label=unit); ax2.invert_yaxis(); ax2.set_title(f"PINN | {title_var}")
    ax2.set_xlabel("r [km]")
    
    # 3. Error Detallado Zoom
    vmax_res = np.nanpercentile(np.abs(data_res), 98) if not np.all(np.isnan(data_res)) else 1e-4
    if vmax_res == 0: vmax_res = 1e-7
    ax3 = fig.add_subplot(total_rows, 4, row*4 + 3)
    im3 = ax3.contourf(R_g/1000, Z_g/1000, data_res, levels=50, cmap='seismic', vmin=-vmax_res, vmax=vmax_res)
    plt.colorbar(im3, ax=ax3, label=unit); ax3.invert_yaxis(); ax3.set_title("Error Detallado (Zoom)")
    ax3.set_xlabel("r [km]")
    
    # 4. Error en Escala Solución
    ax4 = fig.add_subplot(total_rows, 4, row*4 + 4)
    im4 = ax4.contourf(R_g/1000, Z_g/1000, data_res, levels=50, cmap='RdBu_r', vmin=vmin, vmax=vmax)
    plt.colorbar(im4, ax=ax4, label=unit); ax4.invert_yaxis(); ax4.set_title("Error en Escala Real")
    ax4.set_xlabel("r [km]")

if malla_valida:
    # FIGURA 9: Comparativa Global de Desplazamientos
    print("[*] Renderizando Matriz Comparativa de Desplazamientos...")
    fig_disp = plt.figure(figsize=(24, 10))
    plot_comparison_row(fig_disp, 0, 2, ur_exact, ur_pinn, res_ur, "$u_r$ Radial", "m")
    plot_comparison_row(fig_disp, 1, 2, uz_exact, uz_pinn, res_uz, "$u_z$ Vertical", "m")
    plt.tight_layout()
    guardar_figura("09_comparativa_desplazamientos_matlab")
    plt.close()

    # FIGURA 10: Comparativa Global del Tensor de Esfuerzos
    print("[*] Renderizando Matriz Comparativa de Esfuerzos...")
    fig_stress = plt.figure(figsize=(24, 20))
    plot_comparison_row(fig_stress, 0, 4, srr_exact, srr_pinn, res_srr, r"$\sigma_{rr}$", "Pa")
    plot_comparison_row(fig_stress, 1, 4, stt_exact, stt_pinn, res_stt, r"$\sigma_{\theta\theta}$", "Pa")
    plot_comparison_row(fig_stress, 2, 4, szz_exact, szz_pinn, res_szz, r"$\sigma_{zz}$", "Pa")
    plot_comparison_row(fig_stress, 3, 4, srz_exact, srz_pinn, res_srz, r"$\sigma_{rz}$", "Pa")
    plt.tight_layout()
    guardar_figura("10_comparativa_esfuerzos_matlab")
    plt.close()

print(f"\n[✓] PRUEBA DE CONTROL ELECTRÓNICO [{codigo_prueba}] COMPLETADA EXITOSAMENTE.")