import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings
from sgp4.api import Satrec
from sgp4.api import jday
warnings.filterwarnings("ignore")

# --- Константы ---
MU = 3.986004418e5  # км^3/c^2 (гравитационный параметр Земли)
RE = 6378.137  # км (экваториальный радиус)
RP = 6356.7523  # км (полярный радиус)
J2 = 1.0826267e-3
OMEGA_EARTH = 7.292115e-5  # рад/с (скорость вращения Земли)

def deg_to_rad(deg):
    return deg * np.pi / 180.0

def rad_to_deg(rad):
    return rad * 180.0 / np.pi

def tle_to_elements(line1, line2):
    """Парсинг двух строк TLE и возврат основных элементов"""
    incl = float(line2[8:16])  # наклонение, град
    raan = float(line2[17:25])  # долгота восходящего узла, град
    ecc = float("0." + line2[26:33])  # эксцентриситет
    arg_per = float(line2[34:42])  # аргумент перицентра, град
    mean_anom = float(line2[43:51])  # средняя аномалия, град
    mean_motion = float(line2[52:63])  # среднее движение, оборотов/сутки
    
    # Парсинг эпохи TLE
    year_str = line1[18:20]
    year = 2000 + int(year_str) if int(year_str) < 50 else 1900 + int(year_str)
    
    # День года и время (символы 20-32)
    day_str = line1[20:32]
    day_of_year = float(day_str)
    
    # Базовая дата эпохи (1 января + день года)
    epoch_date = datetime(year, 1, 1) + timedelta(days=day_of_year - 1)
    
    # Среднее движение в рад/с
    n = mean_motion * 2 * np.pi / 86400.0
    
    return {
        'incl': deg_to_rad(incl),
        'raan': deg_to_rad(raan),
        'ecc': ecc,
        'arg_per': deg_to_rad(arg_per),
        'mean_anom': deg_to_rad(mean_anom),
        'n': n,
        'epoch': epoch_date
    }

def solve_kepler(M, e, tol=1e-12):
    """Решение уравнения Кеплера методом Ньютона"""
    E = M if e < 0.8 else np.pi
    for _ in range(100):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E -= dE
        if abs(dE) < tol:
            break
    return E

def propagate_satellite(elements, dt_seconds):
    """
    Расчет положения спутника через dt_seconds после эпохи.
    Возвращает: вектор положения в ГСК (км) и географическую долготу/широту подспутниковой точки.
    """
    incl = elements['incl']
    raan0 = elements['raan']
    ecc = elements['ecc']
    arg_per0 = elements['arg_per']
    M0 = elements['mean_anom']
    n = elements['n']
    
    # Большая полуось
    a = (MU / (n**2)) ** (1/3.0)

    # Средняя аномалия на момент t
    M = M0 + n * dt_seconds
    M = M % (2 * np.pi)
    
    # Уравнение Кеплера -> Эксцентрическая аномалия E
    E = solve_kepler(M, ecc)
    
    # Истинная аномалия v
    sin_v = np.sqrt(1 - ecc**2) * np.sin(E) / (1 - ecc * np.cos(E))
    cos_v = (np.cos(E) - ecc) / (1 - ecc * np.cos(E))
    v = np.arctan2(sin_v, cos_v)
    
    # Радиус-вектор r
    r = a * (1 - ecc**2) / (1 + ecc * np.cos(v))
    
    # Вековые возмущения от J2
    p = a * (1 - ecc**2)

    # Уход узла (рад/с)
    raan_dot = -1.5 * J2 * (RE / p)**2 * n * np.cos(incl)
    # Уход аргумента перицентра (рад/с)
    arg_per_dot = 1.5 * J2 * (RE / p)**2 * n * (2 - 2.5 * np.sin(incl)**2)
    
    # Корректируем RAAN и ArgPer на время dt
    raan = raan0 + raan_dot * dt_seconds
    arg_per = arg_per0 + arg_per_dot * dt_seconds
    
    # Пересчет аргумента широты с учетом ухода перицентра
    u = arg_per + v
    
    # # Поворот в ГСК (инерциальную)
    x = r * (np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * np.cos(incl))
    y = r * (np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * np.cos(incl))
    z = r * np.sin(u) * np.sin(incl)
    
    # Подспутниковая точка (Геоцентрическая широта и долгота)
    lat_geocentric = rad_to_deg(np.arcsin(z / r))
    # Долгота в инерциальной системе
    lon_inertial = rad_to_deg(np.arctan2(y, x))
    
    # GMST
    current_date = elements['epoch'] + timedelta(seconds=dt_seconds)
    # Расчет юлианской даты 
    year = current_date.year
    month = current_date.month
    day = current_date.day + current_date.hour/24.0 + current_date.minute/1440.0 + current_date.second/86400.0
    if month <= 2:
        year -= 1
        month += 12
    A = int(year / 100)
    B = 2 - A + int(A / 4)
    JD = int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + day + B - 1524.5
    
    # GMST в часах
    T = (JD - 2451545.0) / 36525.0
    GMST_hours = 6.697374558 + 2400.051336 * T + 0.000025862 * T**2
    GMST_hours = GMST_hours % 24
    GMST_rad = GMST_hours * 2 * np.pi / 24.0
    
    # Исправленная долгота
    lon = lon_inertial - rad_to_deg(GMST_rad)
    lon = (lon + 180) % 360 - 180
    
    return np.array([x, y, z]), lat_geocentric, lon, r

def sgp4_propagate(tle1, tle2, dt_seconds, epoch):
    """Пропагация с помощью SGP4"""
    sat = Satrec.twoline2rv(tle1, tle2)
    minutes_from_epoch = dt_seconds / 60.0
    
    jd_epoch, fr_epoch = jday(epoch.year, epoch.month, epoch.day,
                               epoch.hour, epoch.minute, epoch.second + epoch.microsecond/1e6)
    
    error, position, velocity = sat.sgp4(jd_epoch, fr_epoch + minutes_from_epoch/1440.0)
    
    if error != 0:
        raise ValueError(f"SGP4 error: {error}")
    
    return np.array(position)

def calculate_position_error(my_pos, sgp4_pos):
    return np.linalg.norm(my_pos - sgp4_pos)

def analyze_satellite(tle1, tle2, satellite_name, num_points=500):
    """Анализ погрешности для заданного спутника"""
    
    # Парсим TLE
    elements = tle_to_elements(tle1, tle2)
    epoch = elements['epoch']
    print(f"Эпоха TLE: {epoch.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Период обращения: {2*np.pi/elements['n']/60:.2f} мин")
    print()
    
    # Проверка в нулевой момент времени
    pos_my, lat, lon, r = propagate_satellite(elements, 0)
    pos_sgp4 = sgp4_propagate(tle1, tle2, 0, epoch)
    error = calculate_position_error(pos_my, pos_sgp4)
    print(f"Ошибка в момент эпохи: {error:.6f} км")
    print()
    
    # Параметры для анализа
    orbit_period = 2 * np.pi / elements['n']
    
    # Три временных точки для анализа
    scenarios = [
        ("Текущий момент", 0),
        ("Через 2 дня", 2 * 86400),
        ("Через 6 дней", 6 * 86400)
    ]
    
    # Окно с 3 подграфикам
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle(f"Погрешность модели относительно SGP4 для {satellite_name}", fontsize=16, fontweight='bold')

    all_errors = []
    
    for idx, (label, time_offset) in enumerate(scenarios):
        start_time = time_offset
        end_time = time_offset + orbit_period
        
        time_array = np.linspace(start_time, end_time, num_points)
        errors = []
        
        for dt in time_array:
            pos_my, _, _, _ = propagate_satellite(elements, dt)
            
            try:
                pos_sgp4 = sgp4_propagate(tle1, tle2, dt, epoch)
                error = calculate_position_error(pos_my, pos_sgp4)
                errors.append(error)
            except Exception as e:
                errors.append(np.nan)
        
        errors = np.array(errors)
        valid_errors = errors[~np.isnan(errors)]
        all_errors.append(valid_errors)
        
        # График ошибки
        ax = axes[idx]
        time_hours = time_array / 3600.0 - time_offset / 3600.0

        ax.plot(time_hours, errors, 'b-', linewidth=2, label='Погрешность')
        ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5, alpha=0.3)

        if len(valid_errors) > 0:
            mean_error = np.mean(valid_errors)
            max_error = np.max(valid_errors)
            
            ax.axhline(y=mean_error, color='r', linestyle='--', 
                      linewidth=1.5, alpha=0.7, label=f'Средняя: {mean_error:.1f} км')
            ax.axhline(y=max_error, color='orange', linestyle=':', 
                      linewidth=1.5, alpha=0.7, label=f'Макс: {max_error:.1f} км')

        if len(valid_errors) > 0:
            y_max = np.max(valid_errors)
            y_min = 0

            y_margin = y_max * 0.1
            y_max_with_margin = y_max + y_margin

            ax.set_ylim(y_min, y_max_with_margin)
        
        ax.set_xlabel('Время от начала витка (часы)', fontsize=11)
        ax.set_ylabel('Ошибка (км)', fontsize=11)
        ax.set_title(f'{label} (от {time_offset/86400:.1f} дней от эпохи)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{satellite_name.lower().replace(" ", "_")}_errors.png', dpi=150, bbox_inches='tight')
    plt.show(block=False)

    return all_errors

# --- Данные TLE для МКС от 20 июня 2026 года ---
tle1_iss = "1 25544U 98067A   26170.83410215  .00008787  00000-0  16559-3 0  9999"
tle2_iss = "2 25544  51.6328 286.9925 0004571 206.3215 153.7542 15.49322400572162"

# Парсим TLE
elements_iss = tle_to_elements(tle1_iss, tle2_iss)
print(f"Эпоха TLE: {elements_iss['epoch'].strftime('%Y-%m-%d %H:%M:%S')}")

# --- 1. Расчет текущего положения МКС ---
now = datetime.utcnow()
dt_now = (now - elements_iss['epoch']).total_seconds()

print(f"Текущее время UTC: {now.strftime('%Y-%m-%d %H:%M:%S')}")

# Если TLE устарела, используем время в пределах одного витка
if dt_now < 0:
    print("Эпоха в будущем! Используем положение через 1 час.")
    dt_now = 3600
elif dt_now > 7 * 86400:  # если TLE старше 7 дней
    print("TLE устарела! Используем положение через 1 час от эпохи.")
    dt_now = 3600

# Текущее положение
pos_now, lat_now, lon_now, r_now = propagate_satellite(elements_iss, dt_now)

print(f"\n--- ТЕКУЩЕЕ ПОЛОЖЕНИЕ МКС ---")
print(f"Высота: {r_now - RE:.2f} км")
print(f"Широта: {lat_now:.3f}°")
print(f"Долгота: {lon_now:.3f}°")
print(f"Координаты в ГСК (км): X={pos_now[0]:.1f}, Y={pos_now[1]:.1f}, Z={pos_now[2]:.1f}")
print()

# --- 2. Моделирование трассы с учетом текущего времени ---
T_orbit = 2 * np.pi / elements_iss['n']
print(f"Период обращения: {T_orbit/60:.2f} мин")

# Берем один полный оборот, центрированный вокруг текущего времени
num_points = 500
half_orbit = T_orbit / 2
start_time = dt_now - half_orbit
end_time = dt_now + half_orbit

time_steps = np.linspace(start_time, end_time, num_points)

positions = []
lats = []
lons = []
radii = []

for dt in time_steps:
    pos, lat, lon, r = propagate_satellite(elements_iss, dt)
    positions.append(pos)
    lats.append(lat)
    lons.append(lon)
    radii.append(r)

positions = np.array(positions)

# Берем точку, наиболее близкую к dt_now
idx_current = np.argmin(np.abs(time_steps - dt_now))
lat_track = lats[idx_current]
lon_track = lons[idx_current]

print(f"\nТочка на трассе, соответствующая текущему времени:")
print(f"Широта: {lat_track:.3f}°")
print(f"Долгота: {lon_track:.3f}°")
print(f"Разница с расчетным положением: {abs(lat_track - lat_now):.6f}°, {abs(lon_track - lon_now):.6f}°")

# --- 3. Визуализация 3D орбиты с текущим положением ---
fig1 = plt.figure(figsize=(12, 10))
ax1 = fig1.add_subplot(111, projection='3d')
ax1.set_title("3D Орбита МКС с текущим положением", fontsize=14)

# Земля
u = np.linspace(0, 2 * np.pi, 50)
v = np.linspace(0, np.pi, 50)
x_sphere = RE * np.outer(np.cos(u), np.sin(v))
y_sphere = RE * np.outer(np.sin(u), np.sin(v))
z_sphere = RE * np.outer(np.ones(np.size(u)), np.cos(v))
ax1.plot_surface(x_sphere, y_sphere, z_sphere, color='lightblue', alpha=0.3, edgecolor='none')

# Орбита
ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
         color='red', linewidth=2, alpha=0.6, label='Орбита')

# Текущее положение МКС
ax1.scatter(pos_now[0], pos_now[1], pos_now[2], 
           color='lime', s=200, edgecolors='darkgreen', linewidth=2, 
           label='Текущее положение МКС', zorder=10)

# Оси
ax1.set_xlabel('X (км)')
ax1.set_ylabel('Y (км)')
ax1.set_zlabel('Z (км)')
ax1.legend(loc='upper right')
ax1.set_box_aspect([1,1,1])

# Установка предела
max_r = np.max(np.sqrt(np.sum(positions**2, axis=1)))
ax1.set_xlim([-max_r*1.1, max_r*1.1])
ax1.set_ylim([-max_r*1.1, max_r*1.1])
ax1.set_zlim([-max_r*1.1, max_r*1.1])

plt.tight_layout()
plt.savefig('orbit_3d_current.png', dpi=150)
plt.show(block=False)

# --- 4. Визуализация трассы на карте ---
fig2 = plt.figure(figsize=(14, 7))
ax2 = fig2.add_subplot(111, projection=ccrs.PlateCarree())
ax2.set_title("Трасса МКС с текущим положением", fontsize=14)

# Карта мира
ax2.add_feature(cfeature.LAND, facecolor='lightgray')
ax2.add_feature(cfeature.OCEAN, facecolor='lightblue')
ax2.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax2.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.5)
ax2.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, 
              linewidth=0.5, color='gray', alpha=0.7)

# Трасса
ax2.plot(lons, lats, color='red', linewidth=2, alpha=0.6, 
         transform=ccrs.Geodetic(), label='Трасса')

ax2.scatter(lon_now, lat_now, color='lime', s=200, 
           edgecolors='darkgreen', linewidth=2,
           transform=ccrs.Geodetic(), zorder=10, label='Текущее положение')

# Подпись с координатами
ax2.text(lon_now, lat_now + 5, 
         f'Широта: {lat_now:.2f}°\nДолгота: {lon_now:.2f}°',
         transform=ccrs.Geodetic(),
         horizontalalignment='center',
         fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

ax2.legend(loc='upper right')
ax2.set_global()

plt.tight_layout()
plt.savefig('track_map_current.png', dpi=150)
plt.show(block=False)

tle1_vanguard = "1 00005U 58002B   26168.10376825  .00000300  00000-0  39682-3 0  9999"
tle2_vanguard = "2 00005  34.2450 314.5877 1835533 138.1259 237.5320 10.85999663443275"

# --- Анализ погрешности для VANGUARD 1 ---
errors_vanguard = analyze_satellite(tle1_vanguard, tle2_vanguard, "VANGUARD 1")

# --- Анализ погрешности для МКС ---
errors_iss_analysis = analyze_satellite(tle1_iss, tle2_iss, "ISS")

# Сравнительная таблица
print("Спутник        | Время      | Средняя ошибка | Макс. ошибка")
print("-" * 60)

satellites = [
    ("VANGUARD 1", errors_vanguard),
    ("ISS", errors_iss_analysis)
]

for name, errors_list in satellites:
    labels = ['Эпоха', 'Через 2 дня', 'Через 6 дней']
    for i, (label, errors) in enumerate(zip(labels, errors_list)):
        if len(errors) > 0:
            mean_err = np.mean(errors)
            max_err = np.max(errors)
            if i == 0:
                print(f"{name:12s} | {label:10s} | {mean_err:14.1f} км | {max_err:12.1f} км")
            else:
                print(f"{'':12s} | {label:10s} | {mean_err:14.1f} км | {max_err:12.1f} км")
    print("-" * 60)


input("\nНажмите Enter для завершения программы...")
plt.close('all')