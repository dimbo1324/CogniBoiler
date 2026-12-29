// The unit drawn as a process: fuel and water go in, steam turns the turbine, power goes out.
// Running equipment is quiet; colour is kept for what flows and for what is in alarm. Every
// reading leads to its trend.

import type { CSSProperties, ReactNode } from "react";
import { useHref } from "react-router";

import type { Severity } from "@/alarms/severity";
import type { PlantState, PlcStatus } from "@/api/types";
import { useShowTrend } from "@/trends/useShowTrend";
import {
  formatReading,
  fractionToPercent,
  kelvinToCelsius,
  kilogramsPerSecondToTonnesPerHour,
  pascalsToBar,
  pascalsToKilopascals,
  wattsToMegawatts,
} from "@/units";
import { equipmentInAlarm, severityOn } from "./equipment";

// The span of the drum level instrument, and where the interlock trips on it.
const LEVEL_SPAN_M = 8;
const LEVEL_TRIPS_M = [0.5, 7.8] as const;
const DRUM = { x: 90, y: 38, w: 230, h: 58 };

// Flows at rated load, to show how fast a line runs.
const RATED_STEAM_KG_S = 245;
const RATED_FUEL_KG_S = 19.5;
/** Below this part of rated flow a line stands still. */
const STANDSTILL = 0.02;
/** A few steps of speed: a period that changed with every reading would make the line stutter. */
const SPEED_STEPS = 5;

// The value of a tag is set in a monospaced face, so its width is known without measuring.
const CHAR_EM = 0.6;
const VALUE_SIZE = 19;

function within(value: number): number {
  return Math.min(Math.max(value, 0), 1);
}

interface TagProps {
  x: number;
  y: number;
  name: string;
  value: string;
  unit: string;
  anchor?: "start" | "middle" | "end";
  quality?: string;
  severity?: Severity;
  /** The trend this reading opens. */
  trend?: string;
  testId?: string;
}

/** A reading beside its equipment: the name above, the value and its unit below. */
function Tag({
  x,
  y,
  name,
  value,
  unit,
  anchor = "start",
  quality = "good",
  severity,
  trend,
  testId,
}: TagProps) {
  const showTrend = useShowTrend();
  const trends = useHref("/trends");
  const width = (value.length * VALUE_SIZE + (unit.length + 1) * 13) * CHAR_EM + 14;
  const left = { start: -6, middle: -width / 2, end: 6 - width }[anchor];
  const body = (
    <>
      <text className="tag-name" textAnchor={anchor}>
        {name}
      </text>
      {severity && (
        <rect className={`tag-alarm ${severity}`} x={left} y={5} width={width} height={24} rx={4} />
      )}
      <text className={`tag-value quality-${quality}`} textAnchor={anchor} y={23}>
        {value}
        <tspan className="tag-unit"> {unit}</tspan>
      </text>
      {quality !== "good" && <title>{`The instrument is ${quality}`}</title>}
    </>
  );
  const place = { transform: `translate(${String(x)} ${String(y)})`, "data-testid": testId };
  return trend === undefined ? (
    <g {...place}>{body}</g>
  ) : (
    <a
      {...place}
      href={trends}
      className="tag"
      aria-label={`${name} ${value} ${unit}, open its trend`}
      onClick={(event) => {
        event.preventDefault();
        showTrend(trend);
      }}
    >
      {body}
    </a>
  );
}

/** A pipe, and what moves in it when something does. */
function Pipe({
  d,
  kind,
  flow = 0,
  severity,
}: {
  d: string;
  kind: "water" | "steam" | "fuel" | "gas";
  /** Part of the rated flow. */
  flow?: number;
  severity?: Severity;
}) {
  const step = Math.ceil(within(flow) * SPEED_STEPS);
  return (
    <>
      <path d={d} className={`pipe ${kind} ${severity ? `alarm-${severity}` : ""}`} />
      {flow > STANDSTILL && (
        <path
          d={d}
          className="flow"
          style={{ "--period": `${(3 / step).toFixed(2)}s` } as CSSProperties}
        />
      )}
    </>
  );
}

/** Two triangles, filled as far as the valve is open. */
function Valve({
  x,
  y,
  open,
  upright = false,
}: {
  x: number;
  y: number;
  open: number;
  upright?: boolean;
}) {
  return (
    <g transform={`translate(${String(x)} ${String(y)})${upright ? " rotate(90)" : ""}`}>
      <path
        d="M -11 -9 L 11 9 L 11 -9 L -11 9 Z"
        className="valve"
        style={
          { "--open": `${String(Math.round(fractionToPercent(within(open))))}%` } as CSSProperties
        }
      />
      <path d="M 0 0 V -13 M -6 -13 H 6" className="stem" />
    </g>
  );
}

function outline(severity: Severity | undefined): string {
  return severity ? `equipment alarm-${severity}` : "equipment";
}

export function Mimic({ plant, plc }: { plant: PlantState; plc: PlcStatus | null }) {
  const { boiler, turbine, actuators, condenser, emissions } = plant;
  const conditions = plc?.active_conditions ?? [];
  const inAlarm = equipmentInAlarm(conditions);
  const quality = (sensorId: string) =>
    plant.sensors.find((sensor) => sensor.sensor_id === sensorId)?.quality ?? "good";

  const level = within(boiler.water_level_m / LEVEL_SPAN_M);
  const surface = DRUM.y + DRUM.h * (1 - level);
  const fuel = boiler.fuel_flow_kg_s / RATED_FUEL_KG_S;
  const steam = turbine.steam_flow_kg_s / RATED_STEAM_KG_S;
  const feed = boiler.feedwater_flow_kg_s / RATED_STEAM_KG_S;
  const spray = boiler.spray_flow_kg_s / RATED_STEAM_KG_S;
  const firing = fuel > STANDSTILL ? within(fuel) : 0;
  const flow = (kgPerSecond: number, digits: number) =>
    formatReading(kilogramsPerSecondToTonnesPerHour(kgPerSecond), digits);
  const percent = (fraction: number) => formatReading(fractionToPercent(fraction), 0);

  return (
    // biome-ignore lint/a11y/useSemanticElements: a drawing is no fieldset, and it holds links
    <svg
      className="mimic"
      viewBox="0 0 1000 600"
      role="group"
      aria-label="Process mimic of the boiler and turbine"
    >
      <defs>
        <clipPath id="drum-shape">
          <rect x={DRUM.x} y={DRUM.y} width={DRUM.w} height={DRUM.h} rx={DRUM.h / 2} />
        </clipPath>
        <radialGradient id="glow" cx="50%" cy="85%" r="75%">
          <stop offset="0%" stopColor="var(--heat)" stopOpacity="0.55" />
          <stop offset="100%" stopColor="var(--heat)" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="flame" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stopColor="var(--heat)" />
          <stop offset="100%" stopColor="var(--heat)" stopOpacity="0.15" />
        </linearGradient>
      </defs>

      {/* The furnace with its flames, and the pass where the gas gives its heat to the steam */}
      <path
        d="M 90 130 H 360 V 460 H 278 V 214 L 258 232 V 470 L 222 500 H 126 L 90 470 Z"
        className={outline(inAlarm.furnace)}
      />
      <path
        d="M 92 132 H 256 V 468 L 221 498 H 127 L 92 468 Z"
        fill="url(#glow)"
        style={{ opacity: firing }}
      />
      {firing > 0 &&
        [126, 174, 222].map((x) => (
          <g
            key={x}
            transform={`translate(${String(x)} 484) scale(1 ${String(0.35 + 0.75 * firing)})`}
          >
            <path
              className="flame"
              d="M -15 0 C -20 -34 -5 -48 0 -88 C 7 -50 20 -36 15 0 Z"
              fill="url(#flame)"
            />
          </g>
        ))}
      <Tag
        x={174}
        y={254}
        anchor="middle"
        name="Furnace exit"
        value={formatReading(kelvinToCelsius(boiler.flue_gas_temp_k), 0)}
        unit="°C"
        quality={quality("furnace_gas_temp")}
        severity={severityOn(conditions, "flue_gas_temp_k")}
        trend="furnace_gas_temperature"
        testId="mimic-furnace-gas"
      />
      <Tag
        x={174}
        y={318}
        anchor="middle"
        name="Heat released"
        value={formatReading(wattsToMegawatts(boiler.heat_release_w), 0)}
        unit="MW"
      />

      {/* Fuel */}
      <Pipe d="M 8 484 H 100" kind="fuel" flow={fuel} />
      <Valve x={50} y={484} open={actuators.fuel_valve_position} />
      <Tag
        x={8}
        y={536}
        name={`Fuel, valve ${percent(actuators.fuel_valve_position)} %`}
        value={flow(boiler.fuel_flow_kg_s, 1)}
        unit="t/h"
        quality={quality("fuel_flow")}
        trend="fuel_flow"
        testId="mimic-fuel"
      />

      {/* The drum. Water stands in it; the marks are where the interlock trips. */}
      <path d="M 120 96 V 130 M 238 96 V 130" className="pipe water" />
      <rect
        x={DRUM.x}
        y={DRUM.y}
        width={DRUM.w}
        height={DRUM.h}
        rx={DRUM.h / 2}
        className={outline(inAlarm.drum)}
      />
      <g clipPath="url(#drum-shape)">
        <rect
          x={DRUM.x}
          y={surface}
          width={DRUM.w}
          height={DRUM.y + DRUM.h - surface}
          className="drum-water"
        />
        {LEVEL_TRIPS_M.map((limit) => {
          const y = DRUM.y + DRUM.h * (1 - limit / LEVEL_SPAN_M);
          return <path key={limit} d={`M 200 ${String(y)} H 212`} className="limit" />;
        })}
      </g>
      <Tag
        x={344}
        y={30}
        name="Drum pressure"
        value={formatReading(pascalsToBar(boiler.pressure_pa), 1)}
        unit="bar"
        quality={quality("drum_pressure")}
        severity={severityOn(conditions, "pressure_pa")}
        trend="drum_pressure"
        testId="mimic-drum-pressure"
      />
      <Tag
        x={480}
        y={30}
        name="Drum level"
        value={formatReading(boiler.water_level_m, 2)}
        unit="m"
        quality={quality("drum_level")}
        severity={severityOn(conditions, "water_level_m")}
        trend="drum_level"
        testId="mimic-drum-level"
      />

      {/* From the drum through the superheater to the turbine */}
      <Pipe
        d="M 320 67 H 338 V 152 H 292 V 170 H 346 V 188 H 292 V 206 H 346 V 226 H 600"
        kind="steam"
        flow={steam}
        severity={inAlarm.superheater}
      />
      <Tag
        x={396}
        y={168}
        name="Main steam"
        value={formatReading(kelvinToCelsius(turbine.steam_temp_in_k), 1)}
        unit="°C"
        quality={quality("steam_temp")}
        severity={severityOn(conditions, "steam_temp_k")}
        trend="steam_temperature"
        testId="mimic-steam-temperature"
      />
      <Tag
        x={396}
        y={118}
        name="Steam flow"
        value={flow(turbine.steam_flow_kg_s, 0)}
        unit="t/h"
        quality={quality("steam_flow")}
        trend="steam_flow"
        testId="mimic-steam-flow"
      />
      <Valve x={566} y={226} open={actuators.steam_valve_position} />
      <Tag
        x={566}
        y={174}
        anchor="middle"
        name="Valve"
        value={percent(actuators.steam_valve_position)}
        unit="%"
        trend="steam_valve"
        testId="mimic-turbine-valve"
      />

      {/* Spray water into the steam, to hold its temperature */}
      <Pipe d="M 536 545 V 226" kind="water" flow={spray * 8} />
      <Valve x={536} y={330} open={actuators.spray_valve_position} upright />
      <Tag
        x={556}
        y={318}
        name="Spray"
        value={percent(actuators.spray_valve_position)}
        unit="%"
        trend="spray_valve"
      />

      {/* Turbine and generator */}
      <path d="M 760 226 H 792" className="shaft" />
      <path d="M 600 196 L 760 146 V 306 L 600 256 Z" className="equipment" />
      <path
        d="M 626 190 V 262 M 652 182 V 270 M 678 174 V 278 M 704 166 V 286 M 730 157 V 295"
        className="blades"
      />
      <circle cx={836} cy={226} r={44} className={outline(inAlarm.generator)} />
      <path d="M 816 226 C 822 204 830 204 836 226 S 850 248 856 226" className="wave" />
      <path
        d="M 880 226 H 936 M 936 200 V 252 M 936 226 L 980 206 M 936 226 L 980 246"
        className="grid-line"
      />
      <g transform="translate(836 104)" data-testid="mimic-power">
        <text className="tag-name" textAnchor="middle" y={-34}>
          Output
        </text>
        <text className={`hero quality-${quality("electrical_power")}`} textAnchor="middle" y={8}>
          {formatReading(wattsToMegawatts(turbine.electrical_power_w), 1)}
          <tspan className="hero-unit"> MW</tspan>
        </text>
      </g>

      {/* The condenser and its cooling water */}
      <path d="M 676 290 L 744 311 L 766 372 H 654 Z" className="equipment" />
      <rect x={640} y={372} width={150} height={66} rx={6} className="equipment" />
      <Pipe
        d="M 992 392 H 662 V 418 H 992"
        kind="water"
        flow={condenser.heat_rejected_w > 1e6 ? 0.6 : 0}
      />
      <Tag
        x={820}
        y={330}
        name="Condenser"
        value={formatReading(pascalsToKilopascals(condenser.backpressure_pa), 1)}
        unit="kPa"
        trend="condenser_pressure"
      />
      <Tag
        x={820}
        y={450}
        name="Cooling water out"
        value={formatReading(kelvinToCelsius(condenser.cooling_water_temp_out_k), 0)}
        unit="°C"
      />

      {/* Feedwater: the pump, the valve, the economizer, and up into the drum */}
      <Pipe
        d="M 716 438 V 545 H 300 V 416 H 346 V 398 H 292 V 380 H 346 V 362 H 292 V 344 H 268 V 96"
        kind="water"
        flow={feed}
        severity={inAlarm.feedwater}
      />
      <circle cx={640} cy={545} r={17} className="equipment" />
      <path d="M 648 534 L 626 545 L 648 556 Z" className="stem-fill" />
      <text x={640} y={582} textAnchor="middle" className="tag-name">
        Pump
      </text>
      <Valve x={430} y={545} open={actuators.feedwater_valve_position} />
      <Tag
        x={360}
        y={494}
        name={`Feedwater, valve ${percent(actuators.feedwater_valve_position)} %`}
        value={flow(boiler.feedwater_flow_kg_s, 0)}
        unit="t/h"
        quality={quality("feedwater_flow")}
        trend="feedwater_flow"
        testId="mimic-feedwater"
      />

      {/* What leaves through the stack */}
      <path
        d="M 360 432 H 394 V 268 L 398 262 H 416 L 420 268 V 456 H 360 Z"
        className="equipment"
      />
      <Tag
        x={434}
        y={282}
        name="Stack"
        value={formatReading(kelvinToCelsius(boiler.stack_temp_k), 0)}
        unit="°C"
        trend="stack_temperature"
      />
      <Tag
        x={434}
        y={336}
        name="NOx"
        value={formatReading(emissions.nox_ppmv, 0)}
        unit="ppmv"
        trend="nox"
      />
      <Tag
        x={434}
        y={390}
        name="CO2"
        value={formatReading(emissions.co2_intensity_kg_per_mwh, 0)}
        unit="kg/MWh"
        trend="co2_intensity"
      />

      {plc?.emergency_stop_active && <Tripped>E-STOP: the fuel is shut off</Tripped>}
    </svg>
  );
}

function Tripped({ children }: { children: ReactNode }) {
  return (
    <g transform="translate(730 548)" className="tripped">
      <rect width={262} height={34} rx={6} />
      <text x={131} y={23} textAnchor="middle">
        {children}
      </text>
    </g>
  );
}
