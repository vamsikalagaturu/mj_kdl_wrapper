# Loop Pacing and the Real-Time Factor {#page_howto_pacing}

Who decides how fast a simulation runs, and how to keep your control loop on its period.

---

## step() advances physics; it does not sleep

`mj_kdl::step(&env)` advances MuJoCo by one timestep and services an open viewer. It does **not** wait
for wall time to catch up. Pacing belongs to the loop that owns the timing, not to a physics call:
a `step()` that sleeps spends a time budget it does not own, and does so invisibly at the call
site, which makes it impossible to compose with an application that already paces itself.

A call and a field of the viewer (`viewer.hpp`, `mj_kdl_wrapper::viewer`) make the choice
explicit:

```cpp
void   pace_realtime(Viewer *v);       // sleep out this step's share of wall time
double Viewer::realtime_factor;        // the user's speed setting; 0.0 == uncapped
```

Python binds the same viewer: `env.step()` never sleeps, `viewer.pace()` is
`pace_realtime()`, and `viewer.realtime_factor` is `Viewer::realtime_factor` (see the Python
API guide).

## What step() leaves current

`step()` runs MuJoCo's split step in the order MuJoCo documents for a control loop: `mj_step2`
integrates the commands set since the last `step()`, then `mj_step1` computes the new state's
positions and velocities. After `step()`:

- `update(&env)` reads joint state and scene slots, and `get_body_frame()` / `get_site_frame()`
  return frames, for the same instant; position and velocity sensors describe it too.
- Force, torque and acceleration sensors describe the step just taken (they depend on the
  commands that step applied).
- Commands written by `update(&env)` are applied by the next `step(&env)`.

Writing `qpos`, `qvel` or a mocap pose directly between two steps is fine: `step()` notices and
recomputes before integrating, and so do the frame getters. The cost per cycle is that of one
`mj_step`. With the viewer open, `step()` does nothing while its pause is on or every registered
robot is paused.

## Pausing the whole loop

`step()` holds physics while the viewer is paused, but the loop around it keeps running: an
integrator winds up and a timer counts on. `poll()` opens the tick instead, before anything is
computed, and says what it is for:

```cpp
for (;;) {
    const mj_kdl::RunState state = mj_kdl::poll(&env);
    if (state == mj_kdl::RunState::Stopped) break;   // the window was closed
    if (state == mj_kdl::RunState::Run) {
        mj_kdl::update(&env);
        // ... control, clock, state machine ...
        mj_kdl::step(&env);
    }
    mj_kdl::pace_realtime(&viewer);
}
```

- `poll()` carries out the window's reset, reload, history and edits, so `update()` reads the
  state they left. On a paused tick it also shows them in the window.
- `Run` stands until the `step()` that takes it. A single step in the window is one `Run`.
- `step()` after `Paused` does nothing, even if the pause ended in between: that tick was not
  computed. Without a `poll()` before it, `step()` polls itself.

A reset reaches a controller through `Env::on_reset`. When the user loads a frame of the history or
edits the State panel, `Env::on_state_edit` runs instead, with the measurements already read back:
drop integrators and filters there, since the state and the time may have jumped.

## If your loop has no timing of its own

Call `pace_realtime` once per iteration. This is what the bundled examples do, and it reproduces
the behaviour `step()` used to have implicitly:

```cpp
mj_kdl::Viewer viewer;   // opened with open_viewer(&viewer, &env), or left closed headless
while (mj_kdl::step(&env)) {
    mj_kdl::update(&env);
    // ... control ...
    mj_kdl::pace_realtime(&viewer);
}
```

It is a no-op while the viewer is closed, so a headless path needs no branch - headless runs as
fast as the machine allows, which is usually what you want for a batch or a test.

## If your loop already paces itself

Do not call `pace_realtime`. Two pacers do not cooperate: the slower one wins, the faster one
sees every deadline already missed, and your loop's timing statistics become meaningless. Read
the user's speed setting and scale your own period instead:

```cpp
const double rtf = viewer.realtime_factor;   // 0.0 means uncapped
const long period_ns = (rtf > 0.0) ? static_cast<long>(nominal_ns / rtf) : 0;
```

That keeps the viewer's speed keys working - the user can still slow a demo down or speed it up -
while exactly one component owns the loop's timing.

## The real-time factor

`Viewer::realtime_factor` is the speed setting: `1.0` is wall-clock speed, `0.5` runs at half
speed, `0.0` means uncapped. The viewer's Speed slider and the `-` / `=` keys set it along
Studio's speeds, from 100% down to 0.1% of real time. A value set from code, faster than real
time or uncapped included, stays until the slider moves.

It is written on the control thread - the window thread only queues the change, which
`step()` applies - so it is read without a lock. Read it from the same thread that calls
`step()`.

## Migrating from 0.3.1 and earlier

`step()` used to sleep whenever a viewer existed. If you rely on a windowed run tracking wall
time, add one `pace_realtime` call to your loop, as shown above. Headless runs are unaffected:
they never paced, because pacing only ever happened when a viewer was present.

The symptom of a missed migration is a windowed demo that finishes instantly.
