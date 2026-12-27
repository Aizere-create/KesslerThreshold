import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# PHYSICAL CONSTANTS

EARTH_RADIUS_KM = 6371.0
MU_EARTH = 398600.4418          # km^3 / s^2
SECONDS_PER_DAY = 86400.0
DT_DAYS = 5.0
SIMULATION_YEARS = 200
DT_SECONDS = DT_DAYS * SECONDS_PER_DAY

# Representative density for metallic debris.
MATERIAL_DENSITY_KG_M3 = 2700.0

# ESA MASTER-8 reference population, 1 February 2026.
ESA_COUNTS = {
    "small": 230_000_000,   # 1 mm to 1 cm
    "medium": 1_500_000,     # 1 cm to 10 cm
    "large": 68_450,         # >10 cm
}

# All in meters
SIZE_CLASSES = {
    "small":  (0.001, 0.01),
    "medium": (0.01, 0.10),
    "large":  (0.10, 1.00),
}

CLASS_ORDER = ["small", "medium", "large"]

# NASA breakup model:
# N(>Lc) = 0.1 * M^0.75 * Lc^-1.71
# Lc in metres, M in kg.
FRAGMENT_EXPONENT_MASS = 0.75
FRAGMENT_EXPONENT_SIZE = -1.71

# ESA and NASA use ~10 km/s as a representative debris collision speed.
DEFAULT_FALLBACK_RELATIVE_SPEED_KM_S = 10.0

# Simplified catastrophic/non-catastrophic discriminato: 40 J/g = 40,000 J/kg.
CATASTROPHIC_SPECIFIC_ENERGY_J_KG = 40_000.0

# Prevent pathological numerical overflow.
MAX_OBJECT_COUNT = 1.0e15


# DATA STRUCTURES

@dataclass
class Orbit:
    a_km: float
    e: float
    inclination_rad: float
    raan_rad: float
    arg_perigee_rad: float
    mean_anomaly_rad: float
    diameter_m: float
    mass_kg: float
    size_class: str


# INPUT

def ask_float(prompt, minimum=None):
    while True:
        try:
            value = float(input(prompt).strip())
            if minimum is not None and value < minimum:
                print(f"Enter a value >= {minimum}.")
                continue
            return value
        except ValueError:
            print("Please enter a number.")


def ask_int(prompt, minimum=None):
    while True:
        try:
            value = int(input(prompt).strip())
            if minimum is not None and value < minimum:
                print(f"Enter an integer >= {minimum}.")
                continue
            return value
        except ValueError:
            print("Please enter an integer.")


def get_inputs():
    print("\n=== KESSLER THRESHOLD MODEL ===\n")

    n_objects = ask_int("Initial number of modeled objects: ", 3)

    h_inner = ask_float("Inner altitude of modeled shell (km): ", 200)
    h_outer = ask_float("Outer altitude of modeled shell (km): ", h_inner + 1)

    print("\nScenario:")
    print("A = Business as usual, no active debris removal")
    print("B = Annual active debris removal")
    print("C = Launch moratorium")
    scenario = input("Choose A, B, C: ").strip().upper()

    while scenario not in {"A", "B", "C"}:
        scenario = input("Choose A, B, C: ").strip().upper()

    annual_launches = ask_float(
        "New objects launched/added per year: ", 0
    )

    annual_removal = 0.0
    moratorium_years = 0.0

    if scenario == "B":
        annual_removal = ask_float(
            "Objects actively removed per year: ", 0
        )

    elif scenario == "C":
        moratorium_years = ask_float(
            "Launch moratorium duration (years): ", 0
        )

    seed_text = input(
        "Random seed (press Enter for a random seed): "
    ).strip()

    seed = None if seed_text == "" else int(seed_text)

    return {
        "n_objects": n_objects,
        "h_inner": h_inner,
        "h_outer": h_outer,
        "scenario": scenario,
        "annual_launches": annual_launches,
        "annual_removal": annual_removal,
        "moratorium_years": moratorium_years,
        "seed": seed,
    }


# SIZE MODEL

def class_probabilities():
    total = sum(ESA_COUNTS.values())
    return {
        name: ESA_COUNTS[name] / total
        for name in CLASS_ORDER
    }


def choose_size_class(rng):
    probabilities = class_probabilities()
    classes = CLASS_ORDER
    p = [probabilities[c] for c in classes]
    return rng.choice(classes, p=p)


def random_diameter_m(size_class, rng):
    low, high = SIZE_CLASSES[size_class]
    return 10 ** rng.uniform(math.log10(low), math.log10(high))


def diameter_to_mass_kg(diameter_m):
    radius_m = diameter_m / 2.0
    volume_m3 = (4.0 / 3.0) * math.pi * radius_m ** 3
    return MATERIAL_DENSITY_KG_M3 * volume_m3


# ORBIT GENERATION

def random_orbit(h_inner, h_outer, size_class, rng):
    rp_alt = rng.uniform(h_inner, h_outer)
    ra_alt = rng.uniform(rp_alt, h_outer)

    rp = EARTH_RADIUS_KM + rp_alt
    ra = EARTH_RADIUS_KM + ra_alt

    a = 0.5 * (rp + ra)
    e = (ra - rp) / (ra + rp)

    inclination = math.acos(rng.uniform(-1.0, 1.0))
    raan = rng.uniform(0.0, 2.0 * math.pi)
    arg_perigee = rng.uniform(0.0, 2.0 * math.pi)
    mean_anomaly = rng.uniform(0.0, 2.0 * math.pi)

    diameter = random_diameter_m(size_class, rng)
    mass = diameter_to_mass_kg(diameter)

    return Orbit(
        a_km=a,
        e=e,
        inclination_rad=inclination,
        raan_rad=raan,
        arg_perigee_rad=arg_perigee,
        mean_anomaly_rad=mean_anomaly,
        diameter_m=diameter,
        mass_kg=mass,
        size_class=size_class,
    )


def solve_kepler(M, e, iterations=12):
    M = M % (2.0 * math.pi)
    E = M if e < 0.8 else math.pi

    for _ in range(iterations):
        f = E - e * math.sin(E) - M
        fp = 1.0 - e * math.cos(E)
        E -= f / fp

    return E


def perifocal_state(orbit, time_seconds):
    n = math.sqrt(MU_EARTH / orbit.a_km ** 3)
    M = orbit.mean_anomaly_rad + n * time_seconds

    E = solve_kepler(M, orbit.e)

    # True anomaly
    nu = 2.0 * math.atan2(
        math.sqrt(1.0 + orbit.e) * math.sin(E / 2.0),
        math.sqrt(1.0 - orbit.e) * math.cos(E / 2.0),
    )

    p = orbit.a_km * (1.0 - orbit.e ** 2)

    r = p / (1.0 + orbit.e * math.cos(nu))

    r_pf = np.array([
        r * math.cos(nu),
        r * math.sin(nu),
        0.0,
    ])

    v_pf = math.sqrt(MU_EARTH / p) * np.array([
        -math.sin(nu),
        orbit.e + math.cos(nu),
        0.0,
    ])

    return r_pf, v_pf


def rotation_matrix(orbit):
    O = orbit.raan_rad
    i = orbit.inclination_rad
    w = orbit.arg_perigee_rad

    cO, sO = math.cos(O), math.sin(O)
    ci, si = math.cos(i), math.sin(i)
    cw, sw = math.cos(w), math.sin(w)

    return np.array([
        [
            cO * cw - sO * sw * ci,
            -cO * sw - sO * cw * ci,
            sO * si,
        ],
        [
            sO * cw + cO * sw * ci,
            -sO * sw + cO * cw * ci,
            -cO * si,
        ],
        [
            sw * si,
            cw * si,
            ci,
        ],
    ])


def inertial_velocity(orbit, time_seconds=0.0):
    _, v_pf = perifocal_state(orbit, time_seconds)
    return rotation_matrix(orbit) @ v_pf


def inertial_position(orbit, time_seconds=0.0):
    r_pf, _ = perifocal_state(orbit, time_seconds)
    return rotation_matrix(orbit) @ r_pf


# RELATIVE VELOCITY / COLLISION PHYSICS

def sample_orbits_by_class(h_inner, h_outer, n_per_class, rng):
    result = {c: [] for c in CLASS_ORDER}

    for c in CLASS_ORDER:
        for _ in range(n_per_class):
            result[c].append(
                random_orbit(h_inner, h_outer, c, rng)
            )

    return result


def estimate_pair_relative_velocity_km_s(
    class_a,
    class_b,
    orbit_samples,
    rng,
    time_seconds=0.0,
    pairs=100,
):
    A = orbit_samples[class_a]
    B = orbit_samples[class_b]

    if not A or not B:
        return DEFAULT_FALLBACK_RELATIVE_SPEED_KM_S

    velocities_a = [
        inertial_velocity(o, time_seconds) for o in A
    ]
    velocities_b = [
        inertial_velocity(o, time_seconds) for o in B
    ]

    values = []

    for _ in range(pairs):
        va = velocities_a[rng.integers(0, len(velocities_a))]
        vb = velocities_b[rng.integers(0, len(velocities_b))]

        values.append(float(np.linalg.norm(va - vb)))

    if not values:
        return DEFAULT_FALLBACK_RELATIVE_SPEED_KM_S

    return float(np.mean(values))


def representative_diameter(class_name):
    low, high = SIZE_CLASSES[class_name]
    return math.sqrt(low * high)


def representative_radius_m(class_name):
    return representative_diameter(class_name) / 2.0


def collision_cross_section_m2(class_a, class_b):
    r_a = representative_radius_m(class_a)
    r_b = representative_radius_m(class_b)

    # Geometrical collision cross-section.
    return math.pi * (r_a + r_b) ** 2


def shell_volume_km3(h_inner, h_outer):
    r_inner = EARTH_RADIUS_KM + h_inner
    r_outer = EARTH_RADIUS_KM + h_outer

    return (4.0 / 3.0) * math.pi * (
        r_outer ** 3 - r_inner ** 3
    )


def pair_probability_per_timestep(
    class_a,
    class_b,
    relative_velocity_km_s,
    shell_volume_km3_value,
):
    sigma_km2 = collision_cross_section_m2(
        class_a, class_b
    ) / 1.0e6

    # lambda_pair = sigma * v / V
    # units are (km^2 * km/s) / km^3 = 1/s
    rate = (
        sigma_km2
        * relative_velocity_km_s
        / shell_volume_km3_value
    )

    x = rate * DT_SECONDS

    # Numerically stable for very small x.
    if x < 1.0e-8:
        return x

    return 1.0 - math.exp(-x)


def unordered_pair_count(n_a, n_b, same_class):
    if same_class:
        return max(0.0, n_a * (n_a - 1.0) / 2.0)

    return n_a * n_b


# FRAGMENTATION

def cumulative_fragments(mass_kg, characteristic_length_m):
    if mass_kg <= 0.0:
        return 0.0

    return (
        0.1
        * (mass_kg ** FRAGMENT_EXPONENT_MASS)
        * (characteristic_length_m ** FRAGMENT_EXPONENT_SIZE)
    )


def fragment_expectations(
    mass_a,
    mass_b,
    relative_velocity_km_s,
):
    target = max(mass_a, mass_b)
    projectile = min(mass_a, mass_b)

    if target <= 0.0 or projectile <= 0.0:
        return {c: 0.0 for c in CLASS_ORDER}, False

    # Projectile kinetic energy in joules.
    velocity_m_s = relative_velocity_km_s * 1000.0
    projectile_energy = 0.5 * projectile * velocity_m_s ** 2

    # Simplified specific impact energy in J/kg.
    specific_energy = projectile_energy / target
    catastrophic = (
        specific_energy >= CATASTROPHIC_SPECIFIC_ENERGY_J_KG
    )

    if catastrophic:
        effective_mass = mass_a + mass_b
    else:
        # NASA breakup model's empirical non-catastrophic effective mass.
        effective_mass = (
            projectile * relative_velocity_km_s ** 2
        )

    n_gt_large = cumulative_fragments(
        effective_mass, 0.10
    )
    n_gt_medium = cumulative_fragments(
        effective_mass, 0.01
    )
    n_gt_small = cumulative_fragments(
        effective_mass, 0.001
    )

    large = max(0.0, n_gt_large)
    medium = max(0.0, n_gt_medium - n_gt_large)
    small = max(0.0, n_gt_small - n_gt_medium)

    return {
        "small": small,
        "medium": medium,
        "large": large,
    }, catastrophic


def random_fragment_counts(
    expected,
    rng,
):
    result = {}

    for c in CLASS_ORDER:
        mean = max(0.0, expected[c])
        if mean > 9.0e15:
            result[c] = mean
        else:
            result[c] = float(rng.poisson(mean))

    return result


# INITIAL POPULATION

def initialize_population(n_objects, h_inner, h_outer, rng):
    probabilities = class_probabilities()

    counts = {
        c: 0.0 for c in CLASS_ORDER
    }

    diameters = {
        c: [] for c in CLASS_ORDER
    }

    for _ in range(n_objects):
        c = choose_size_class(rng)
        counts[c] += 1.0

        d = random_diameter_m(c, rng)
        diameters[c].append(d)

    # If N is small, proportional sampling don't produce large objects.
    orbit_samples = sample_orbits_by_class(
        h_inner,
        h_outer,
        n_per_class=50,
        rng=rng,
    )

    return counts, diameters, orbit_samples, probabilities


# ACTIVE REMOVAL

def apply_active_removal(counts, annual_removal):
    remaining = max(0.0, annual_removal)

    # It removes large objects first
    for c in ["large", "medium", "small"]:
        removed = min(counts[c], remaining)
        counts[c] -= removed
        remaining -= removed

        if remaining <= 0:
            break

    return annual_removal - remaining


# LAUNCHES

def launch_objects(counts, annual_launches, rng):
    if annual_launches <= 0:
        return

    # Launches are treated as new objects
    launch_counts = rng.multinomial(
        int(round(annual_launches)),
        [
            class_probabilities()["small"],
            class_probabilities()["medium"],
            class_probabilities()["large"],
        ],
    )

    for i, c in enumerate(CLASS_ORDER):
        counts[c] += float(launch_counts[i])


# SIMULATION

def scenario_launches_this_year(
    scenario,
    annual_launches,
    year,
    moratorium_years,
):
    if scenario == "C":
        if year < moratorium_years:
            return 0.0

    return annual_launches


def run_simulation(config):
    rng = np.random.default_rng(config["seed"])

    counts, diameters, orbit_samples, probabilities = initialize_population(
        config["n_objects"],
        config["h_inner"],
        config["h_outer"],
        rng,
    )

    V = shell_volume_km3(
        config["h_inner"],
        config["h_outer"],
    )

    steps = int(
        SIMULATION_YEARS * 365.25 / DT_DAYS
    )

    yearly_records = []
    pair_records = []

    cumulative_collisions = 0.0
    cumulative_fragments = {
        c: 0.0 for c in CLASS_ORDER
    }

    print("\nInitial population:")
    for c in CLASS_ORDER:
        print(
            f"  {c:>6}: {counts[c]:,.0f} "
            f"({probabilities[c] * 100:.5f}%)"
        )

    print(f"\nModeled shell volume: {V:,.3e} km^3")

    print("\nESA-calibrated size probabilities:")
    for c in CLASS_ORDER:
        print(
            f"  {c:>6}: "
            f"{probabilities[c] * 100:.6f}%"
        )

    print("\nRunning 200-year simulation...\n")

    current_year = 0

    for step in range(steps + 1):
        time_seconds = step * DT_SECONDS
        year = time_seconds / (365.25 * SECONDS_PER_DAY)

        # Recalibrate relative velocities every 30 days.
        if step % max(1, int(30 / DT_DAYS)) == 0:
            relative_velocities = {}

            for i, a in enumerate(CLASS_ORDER):
                for b in CLASS_ORDER[i:]:
                    relative_velocities[(a, b)] = (
                        estimate_pair_relative_velocity_km_s(
                            a,
                            b,
                            orbit_samples,
                            rng,
                            time_seconds,
                            pairs=100,
                        )
                    )

        # Apply annual launch/removal changes at the start of each year.
        year_floor = int(math.floor(year))

        if year_floor > current_year:
            current_year = year_floor

            launches = scenario_launches_this_year(
                config["scenario"],
                config["annual_launches"],
                current_year,
                config["moratorium_years"],
            )

            launch_objects(
                counts,
                launches,
                rng,
            )

            if config["scenario"] == "B":
                apply_active_removal(
                    counts,
                    config["annual_removal"],
                )

        if step == 0:
            # Store initial state before collisions.
            yearly_records.append({
                "year": 0.0,
                "small": counts["small"],
                "medium": counts["medium"],
                "large": counts["large"],
                "total": sum(counts.values()),
                "cumulative_collisions": 0.0,
            })

        step_collisions = 0.0
        step_fragments = {
            c: 0.0 for c in CLASS_ORDER
        }

        # CLASS-PAIR COLLISIONS

        for i, a in enumerate(CLASS_ORDER):
            for b in CLASS_ORDER[i:]:

                key = (a, b)
                vrel = relative_velocities[key]

                p_pair = pair_probability_per_timestep(
                    a,
                    b,
                    vrel,
                    V,
                )

                pair_count = unordered_pair_count(
                    counts[a],
                    counts[b],
                    a == b,
                )

                expected_collisions = (
                    pair_count * p_pair
                )

                if expected_collisions > 1.0e15:
                    collisions = expected_collisions
                else:
                    collisions = float(
                        rng.poisson(
                            max(0.0, expected_collisions)
                        )
                    )

                # Cannot have more collisions than available objects.
                if a == b:
                    collisions = min(
                        collisions,
                        math.floor(counts[a] / 2.0),
                    )
                else:
                    collisions = min(
                        collisions,
                        counts[a],
                        counts[b],
                    )

                if collisions <= 0:
                    pair_records.append({
                        "year": year,
                        "class_a": a,
                        "class_b": b,
                        "relative_velocity_km_s": vrel,
                        "pair_probability_per_5_days": p_pair,
                        "expected_collisions": expected_collisions,
                        "actual_collisions": 0.0,
                    })
                    continue

                # Use representative class masses for aggregate breakup.
                d_a = representative_diameter(a)
                d_b = representative_diameter(b)

                m_a = diameter_to_mass_kg(d_a)
                m_b = diameter_to_mass_kg(d_b)

                expected_fragments, catastrophic = (
                    fragment_expectations(
                        m_a,
                        m_b,
                        vrel,
                    )
                )

                # One aggregate collision count may represent many statistically similar events.
                fragment_means = {
                    c: expected_fragments[c] * collisions
                    for c in CLASS_ORDER
                }

                fragment_counts = random_fragment_counts(
                    fragment_means,
                    rng,
                )

                # Remove parents
                if a == b:
                    counts[a] -= 2.0 * collisions
                else:
                    counts[a] -= collisions
                    counts[b] -= collisions

                # Add fragments
                for c in CLASS_ORDER:
                    counts[c] += fragment_counts[c]
                    step_fragments[c] += fragment_counts[c]
                    cumulative_fragments[c] += fragment_counts[c]

                step_collisions += collisions
                cumulative_collisions += collisions

                pair_records.append({
                    "year": year,
                    "class_a": a,
                    "class_b": b,
                    "relative_velocity_km_s": vrel,
                    "pair_probability_per_5_days": p_pair,
                    "expected_collisions": expected_collisions,
                    "actual_collisions": collisions,
                    "catastrophic": catastrophic,
                })

        # Clamp numerical noise
        for c in CLASS_ORDER:
            counts[c] = max(0.0, min(counts[c], MAX_OBJECT_COUNT))

        # Record yearly state approximately once per year
        if abs(year - round(year)) < (DT_DAYS / 365.25):
            yearly_records.append({
                "year": round(year, 3),
                "small": counts["small"],
                "medium": counts["medium"],
                "large": counts["large"],
                "total": sum(counts.values()),
                "cumulative_collisions": cumulative_collisions,
                "new_small_fragments": step_fragments["small"],
                "new_medium_fragments": step_fragments["medium"],
                "new_large_fragments": step_fragments["large"],
            })

        if (
            step % max(1, int(10 * 365.25 / DT_DAYS)) == 0
            and step > 0
        ):
            print(
                f"Year {year:6.1f} | "
                f"total={sum(counts.values()):.3e} | "
                f"collisions={cumulative_collisions:.3e}"
            )

        if sum(counts.values()) >= MAX_OBJECT_COUNT:
            print(
                "\nPopulation exceeded numerical safety limit. "
                "Simulation stopped."
            )
            break

    return counts, yearly_records, pair_records


# OUTPUT

def save_csv(records, path):
  if not records:
    return

  fieldnames = []
  seen = set()

  for record in records:
    for key in record.keys():
      if key not in seen:
        fieldnames.append(key)
        seen.add(key)

  with open(path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
      f,
      fieldnames=fieldnames,
      extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(records)


def print_pair_probability_table(pair_records):
    if not pair_records:
        return

    first = {}

    for record in pair_records:
        key = (
            record["class_a"],
            record["class_b"],
        )

        if key not in first:
            first[key] = record

    print("\n=== INITIAL / EARLY-TIME PAIR PROBABILITIES ===")
    print(
        "Probability is for ONE representative pair during ONE 5-day step."
    )

    for key, record in first.items():
        print(
            f"{key[0]:>6}-{key[1]:<6} | "
            f"v_rel={record['relative_velocity_km_s']:.3f} km/s | "
            f"P={record['pair_probability_per_5_days']:.3e} | "
            f"expected collisions={record['expected_collisions']:.3e}"
        )

def plot_debris_with_critical_number(yearly_records, critical_number):
  years = [record["year"] for record in yearly_records]
  debris = [record["total"] for record in yearly_records]

  plt.figure(figsize=(12, 6))

  plt.plot(
    years,
    debris,
    linewidth=2,
    label="Total debris"
  )

  plt.axhline(
    y=critical_number,
    linestyle="--",
    linewidth=2,
    label=f"Critical number = {critical_number:,.0f}"
  )

  plt.xlabel("Year")
  plt.ylabel("Number of debris objects")
  plt.title("Orbital Debris Population and Critical Threshold")

  plt.yscale("log")  # Important because debris can grow exponentially

  plt.grid(True, which="both", alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()


def main():
    config = get_inputs()

    print("\nModel assumptions:")
    print("- ESA 2026 size populations are used as the class-probability calibration.")
    print("- Diameters are sampled log-uniformly within each class.")
    print("- Orbits are Keplerian ellipses contained inside the selected altitude shell.")
    print("- Relative velocity is calculated from 3-D inertial velocity vectors.")
    print("- Collision probability is derived from cross-section, velocity and volume.")
    print("- Fragment counts use a NASA breakup-model-inspired power law.")
    print("- Fragments are sampled stochastically with Poisson statistics.")
    print("- Natural atmospheric decay is not explicitly propagated in this reduced model.")
    print("- The model tracks 1 mm to 1 m objects; >1 m objects are not represented separately.")
    print()

    final_counts, yearly_records, pair_records = run_simulation(config)

    print("\n=== FINAL POPULATION ===")
    for c in CLASS_ORDER:
        print(
            f"{c:>6}: {final_counts[c]:,.3e}"
        )

    print(
        f"\nTotal: {sum(final_counts.values()):,.3e}"
    )

    print_pair_probability_table(pair_records)

    output_dir = Path("kessler_output")
    output_dir.mkdir(exist_ok=True)

    save_csv(
        yearly_records,
        output_dir / "yearly_population.csv",
    )

    save_csv(
        pair_records,
        output_dir / "collision_pair_statistics.csv",
    )

    plot_debris_with_critical_number(
      yearly_records,
      critical_number=1000000
    )

    print("\nFiles saved:")
    print("  kessler_output/yearly_population.csv")
    print("  kessler_output/collision_pair_statistics.csv")



if __name__ == "__main__":
    main()
