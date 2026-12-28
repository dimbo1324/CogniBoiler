// Every workspace of the console, in the order they stand on the deck.

import type { Workspace } from "@/deck/workspace";
import {
  AccessIcon,
  AlarmsIcon,
  ControlIcon,
  DiagnosisIcon,
  EngineerIcon,
  OverviewIcon,
  PlatformIcon,
  TrendsIcon,
} from "@/ui/icons";
import { Access } from "./access/Access";
import { Alarms } from "./alarms/Alarms";
import { Control } from "./control/Control";
import { Diagnosis } from "./diagnosis/Diagnosis";
import { Engineer } from "./engineer/Engineer";
import { Overview } from "./overview/Overview";
import { Platform } from "./platform/Platform";
import { Trends } from "./trends/Trends";

export const WORKSPACES: readonly Workspace[] = [
  {
    path: "/",
    name: "Overview",
    title: "Overview",
    purpose: "The unit at a glance: process, PLC, alarms and diagnosis",
    glyph: OverviewIcon,
    Content: Overview,
  },
  {
    path: "/trends",
    name: "Trends",
    title: "Trends",
    purpose: "Every value over time, and the KPIs of the range",
    glyph: TrendsIcon,
    Content: Trends,
  },
  {
    path: "/alarms",
    name: "Alarms",
    title: "Alarms",
    purpose: "What stands now, what was before, and who has seen it",
    glyph: AlarmsIcon,
    Content: Alarms,
  },
  {
    path: "/diagnosis",
    name: "Diagnosis",
    title: "Early diagnosis",
    purpose: "Trouble that no alarm shows yet, with the reasons for it",
    glyph: DiagnosisIcon,
    Content: Diagnosis,
  },
  {
    path: "/control",
    name: "Control",
    title: "Control",
    purpose: "Load, mode, setpoints, valves and the emergency stop",
    glyph: ControlIcon,
    permission: "set_load",
    Content: Control,
  },
  {
    path: "/engineer",
    name: "Engineer",
    title: "Engineer",
    purpose: "The simulated plant: its pace, its faults, its scenarios",
    glyph: EngineerIcon,
    permission: "control_simulation",
    Content: Engineer,
  },
  {
    path: "/access",
    name: "Access",
    title: "Access",
    purpose: "Who may do what, and who did what",
    glyph: AccessIcon,
    permission: "manage_users",
    Content: Access,
  },
  {
    path: "/platform",
    name: "Platform",
    title: "Platform",
    purpose: "The services behind the plant, and how fresh the data is",
    glyph: PlatformIcon,
    Content: Platform,
  },
];
