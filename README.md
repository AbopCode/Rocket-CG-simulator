# Rocket CG Simulator

A desktop app that shows how the **centre of gravity (CG)** of a real orbital launch
vehicle moves during ascent, from liftoff to payload separation. Built for a first-year
Engineering Mechanics experiential-learning demo on the change in a rocket's CG.

Presets: **NASA SLS Block 1**, **ISRO LVM3**, **SpaceX Falcon 9 Block 5** and
**NASA Saturn V**, plus a **custom vehicle builder**. You can watch the propellant drain
in 3D x-ray, see the CG marker slide and jump at every separation, and read the numbers
from the plots and the results table.

---

## 1. Setup and run (one command)

You need **Python 3.11, 3.12 or 3.13**; 3.12 is recommended. If you install it from
[python.org](https://www.python.org) on Windows, tick **"Add python.exe to PATH"**.

**Windows:** double-click `run_windows.bat`, or run this in a terminal from this folder:

```bat
run_windows.bat
```

**macOS / Linux:**

```bash
./run_mac.sh
```

On the first run the script creates a private environment in `.venv` and installs the
packages. This needs internet once and takes 2–5 minutes. After that the app starts
straight away and runs **fully offline**.

> **Before Monday:** run the script once on the classroom laptop while it is online, so
> that the install is done and tested before the class.

### Manual setup (if you prefer)

Windows:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m rocketcg
```

macOS / Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m rocketcg
```

### Command-line options

| Option | What it does |
|---|---|
| `--vehicle LVM3` | Opens with this preset. Keys: `SLS_B1`, `LVM3`, `F9_B5`, `SATURN_V`. |
| `--quality medium` | 3D quality: `high` (ambient-occlusion shading), `medium` or `basic`. |
| `--safe` | Same as `--quality basic`. Use it on old or integrated graphics, or if the 3D view is black. |
| `--check` | Runs every preset without the GUI and prints the sanity-check tables. |

The options also work through the launchers, for example `run_windows.bat --safe`.

---

## 2. Using the app

**Left panel**
- Choose the vehicle and launch site, and turn on Earth rotation if you want it.
- Guidance settings: pitch-over time, kick angle and kick duration.
- Event settings: fairing jettison by altitude or by dynamic pressure, payload mass, and the coast before payload release.
- Press **Run simulation**.
- Display options: x-ray mode, CG ruler, plumes, and the camera presets (Side, Chase, CG close-up, Free).

**Centre: 3D view and transport bar**

| Control | Action |
|---|---|
| ⏮ | Restart |
| ⏪ / ⏩ | Previous / next event |
| ▶ | Play / pause |
| Slider | Scrub through the flight |
| Speed box | 1× to 50× |

Keyboard: **Space** = play/pause, **← / →** = previous/next event, **X** = x-ray.
In the 3D view, drag to orbit and use the scroll wheel to zoom. This switches the camera to *Free*; click a camera preset to go back.

**Right tabs**
- **Live plots:** CG (from the nose and from the base), mass, altitude, velocity, acceleration in g, and dynamic pressure. Each plot has event markers and a time cursor.
- **Results table:** CG and mass at each event, and the CG shift between events. Double-click a row to jump to that event.
- **Compare:** the CG history of two vehicles on one chart. Try *LVM3 vs Falcon 9* (solids vs all-liquid).
- **Sanity check:** simulated staging times and altitudes against published figures. The same table is printed in the console after every run.
- **Data sources:** every number in the data file with its source. Estimated values are highlighted in amber and can be filtered.

**Exports:** time history as CSV, the 3D view as PNG, the plots as PNG, and the whole ascent as an MP4 video at the selected speed.

### Suggested demo script (about 10 minutes)

1. **LVM3, Side camera, x-ray on (X).** Play at 5×. While the S200 boosters burn, the
   grains get thinner from the inside out but **their CG does not move**. When the L110
   lights at T+108 s, its liquid levels start to fall and the CG creeps **aft**.
2. **Next event (→) to booster separation.** Point out the banner: two heavy, mostly-empty
   motors leave, and the CG **jumps forward** (towards the nose).
3. **CG close-up camera** during the L110 burn. The ghost ring marks the liftoff CG.
   Compare the live CG ring with it.
4. **Results table:** read the CG jump at each separation.
5. **Compare tab: LVM3 vs Falcon 9.** All-liquid vs solid boosters. The shapes of the CG
   curves differ, and both jump towards the nose at each staging.
6. **Saturn V in x-ray:** the S-IC RP-1 tank sits *below* the LOX tank. Watch the two
   levels fall at the mixture ratio.

---

## 3. What the model does

All physics lives in `rocketcg/physics` and `rocketcg/massprops`. The code is written so it
can be shown in a lecture.

### Trajectory (`physics/simulator.py`)
- A 2D point mass over a round Earth (R = 6371 km, μ = 3.986×10¹⁴ m³/s²), with optional
  Earth rotation at the chosen latitude.
- **Guidance:**
  - vertical rise, then a pitch-over kick (time, angle and duration are inputs), then a gravity turn: thrust follows the velocity vector;
  - above about 90 km an optional *altitude hold* tilts the thrust up just enough to stop the vehicle falling back during the long upper-stage burns. This stands in for real closed-loop guidance.
- **Engines** (`physics/propulsion.py`):
  - Liquids: thrust and Isp are interpolated between sea-level and vacuum values by ambient pressure, and ṁ = T / (Isp·g₀).
  - Solids: a normalised **thrust-time curve** sets ṁ(t), so the propellant burns out exactly at burn time; thrust is ṁ·Isp(p)·g₀.
- **Atmosphere:** US Standard Atmosphere 1976 (`physics/atmosphere.py`). Drag uses a Mach-dependent C_d table (`physics/aero.py`).
- **Integration:** fixed-step RK4 (Δt = 0.1 s by default). Events are found exactly by root-finding inside the step, in this order:
  1. liftoff
  2. booster burnout / separation
  3. Max-Q
  4. core cutoff / separation
  5. fairing jettison (by altitude or q)
  6. upper-stage cutoff
  7. payload separation, where the run stops
- **Mass properties** are recomputed at every step.

### CG model (`massprops/`)
The vehicle is a stack of components: tanks, engines, thrust structures, interstages,
boosters, fairing and payload. Each one has its own mass and position, measured in metres
**from the nose tip at liftoff**. CG from the base is also shown.

- **Liquid tanks** (`LiquidTank`):
  - Each tank is filled at the mixture ratio and drains at that ratio.
  - Under thrust the liquid sits at the bottom, so the level is h = m/(ρA) and the tank's CG is at *bottom − h/2*. As the tank empties, its CG slides aft.
- **Solid grains** (`SolidGrain`):
  - A hollow cylinder burning radially outwards: r_bore = √(R² − m/(ρπL)).
  - The grain keeps its length and stays centred, so **its CG does not move**; only its mass drops.
- **Totals:** total mass, CG = Σmᵢxᵢ / Σmᵢ, CG shift since liftoff, and pitch moment of
  inertia about the CG (each part's own inertia plus the parallel-axis term, including the
  side offset of the boosters).
- **Separations** remove whole component groups, so the CG jumps in one step. Every event
  records the CG before and after, and has a one-line explanation of why the CG moved
  the way it did.

### 3D (`render/`)
- PyVista/VTK with physically based materials inside the Qt window.
- **Vehicles:** procedural meshes in correct proportions.
- **Textures:** brushed-metal engines, white paint, SLS orange foam, Saturn V roll pattern, carbon interstage on Falcon 9.
- **Lighting:** an image-based environment and a sky that darkens with altitude.
- **Plumes:** they widen as the outside pressure drops. Solid plumes are smoky and orange; liquid plumes look different for each propellant.
- **Separations:** spent stages, boosters and fairings drift away, following the vehicle's actual acceleration.
- **X-ray mode:** shows liquid levels and grain bores.

---

## 4. Simplifications (say these out loud in the demo)

- **Coasts are not modelled:** every stage burns straight through. Saturn V's S-IVB and
  the SLS ICPS burn their full load at once. Because of this, the SLS run ends very high
  (about 2000 km), where the real ICPS would park in orbit and later fire again for the Moon.
- **Burn times act as caps.** Liquids run at constant throttle, except for Saturn V's
  centre-engine cutoff, which is modelled. The real vehicles throttle through Max-Q.
- **The gravity turn is open-loop and sensitive.** A few tenths of a degree in the kick
  angle changes the final altitude. The presets have been tuned so each vehicle reaches orbit-like altitudes.
- **Tank, engine and structure positions** inside each stage come from published lengths
  and diameters. The split between tanks and structure is a reasoned **estimate**.
- **Shading:** the "high" quality setting uses screen-space ambient occlusion for soft
  contact shading. Real shadow maps were tried, but VTK's shadow pass breaks the physically
  based materials, so SSAO is used instead.
- **Drag acts along the body.** There is no lift and no attitude dynamics: the vehicle is
  a point mass that is drawn pointing along its thrust.

---

## 5. Editing the data (`rocketcg/data/rocket_data.yaml`)

Every number is written as

```yaml
some_value: {v: 1141, src: "TEXT - at normal boiling point", est: false}
```

- `v` is the value in SI units.
- `src` is a reference key, listed at the top of the file, plus a note.
- `est: true` marks a value that is **estimated or derived**. 107 values are flagged
  this way. They appear in amber in the **Data sources** tab, so you can see what to verify.

To change a vehicle, edit its block under `vehicles:` and restart the app. The file is
checked when it loads, and a bad value gives a clear error. Custom vehicles from the
builder can be saved as YAML (**Export YAML…** in the builder) and pasted into the file.

> The figures were compiled from public sources: NASA, ISRO, SpaceX and Aerojet
> Rocketdyne fact sheets, press kits and user's guides. **Check any number you quote in
> a report against the original source.**

---

## 6. Verification

Run the unit tests:

```bash
.venv/bin/python -m pytest -q
```

On Windows: `.venv\Scripts\python -m pytest -q`. There are 30 tests:

- liftoff mass of every preset equals the sum taken directly from the data file;
- two-point-mass CG (3 kg at 0 m and 1 kg at 4 m → CG at 1 m, I = 12 kg·m²);
- dropping a mass makes the CG jump;
- a draining liquid tank's CG moves aft, while a solid grain's CG stays put as its bore grows;
- mass and propellant never go negative, and mass never increases;
- the CG stays inside the vehicle;
- staging events happen in the correct order (booster burnout < booster separation < stage separations < upper cutoff < payload separation, and every cutoff comes before its separation);
- every stage separation moves the CG towards the nose;
- the atmosphere matches the USSA76 tables.

**Sanity check against published flights** (printed after every run; `--check` prints all four):

| Vehicle | Item | Published | Simulated |
|---|---|---|---|
| SLS Block 1 (Artemis I) | liftoff mass | 2608 t | 2607.6 t |
| | booster separation | 132 s | 132.0 s |
| | core cutoff | 484 s | 476.5 s |
| LVM3 (Chandrayaan-3) | liftoff mass | 640 t | 643.9 t |
| | booster separation | 127.2 s | 131.0 s |
| | L110 separation | 305.7 s | 313.1 s |
| | payload separation | 969.1 s | 968.2 s |
| Falcon 9 (Starlink) | first-stage cutoff | 147 s / 68 km | 142.3 s / 65.8 km |
| | second-stage cutoff | 526 s | 518.8 s |
| Saturn V (Apollo 11) | S-IC cutoff | 161.6 s / 67 km | 161.6 s / 68.0 km |
| | S-II cutoff | 548.2 s | 529.0 s |
| | S-IVB first cutoff | 699.3 s | 680.1 s |

Timing agrees to within a few percent. Altitudes late in the flight differ more because
of the simple guidance and the skipped coasts.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| 3D view is black, flickers or the app crashes on start | Run `run_windows.bat --safe`. Also update the graphics driver. |
| App is slow | In the Display box set quality to *medium* or *basic*. |
| `Python was not found` on Windows | Install Python 3.12 from python.org with "Add to PATH" ticked, delete the `.venv` folder, and run the launcher again. |
| Install failed part-way | Delete the `.venv` folder and run the launcher again while online. |
| MP4 export fails | Make sure `imageio-ffmpeg` is installed: `pip install -r requirements.txt`. |
| Changed the YAML and the app shows an error | The message names the bad key. Fix it, or restore the file from a backup copy. |

---

## 8. Project layout

```
rocket_cg/
├── run_windows.bat / run_mac.sh    one-command setup + launch
├── requirements.txt                tested package versions
├── rocketcg/
│   ├── __main__.py                 entry point (python -m rocketcg)
│   ├── data/
│   │   ├── rocket_data.yaml        all vehicle / engine / propellant data with sources
│   │   └── loader.py               reads + validates the YAML into dataclasses
│   ├── physics/
│   │   ├── atmosphere.py           US Standard Atmosphere 1976
│   │   ├── aero.py                 Mach-dependent drag coefficient
│   │   ├── propulsion.py           liquid engines + solid motors (thrust curve)
│   │   ├── simulator.py            RK4 integrator, guidance, events
│   │   └── setup.py                default settings per vehicle
│   ├── massprops/
│   │   ├── components.py           tanks, grains, structures; mass/CG/inertia sums
│   │   └── vehicle.py              builds the component stack from the data file
│   ├── render/                     PyVista meshes, materials, textures, 3D scene
│   ├── ui/                         Qt main window, plots, custom builder, theme
│   ├── sanity.py                   comparison with published flight data
│   └── export.py                   CSV and MP4 export
└── tests/                          pytest unit tests
```
