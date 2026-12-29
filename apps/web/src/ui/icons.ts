// The console's icon vocabulary: one meaning, one glyph, chosen once here.
//
// Code imports a meaning (`AlarmsIcon`), never a glyph's name, so the same idea cannot end up
// drawn in two ways. Each export is a plain reference, so a glyph nothing uses is dropped from
// the bundle.

import {
  Activity,
  BellRing,
  BrushCleaning,
  ChartLine,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  CircleDot,
  CircleX,
  ClipboardList,
  CodeXml,
  Droplets,
  Expand,
  Flame,
  FlaskConical,
  Gauge,
  GripVertical,
  Hand,
  HeartPulse,
  History,
  KeyRound,
  LayoutDashboard,
  LayoutGrid,
  Leaf,
  LoaderCircle,
  LogOut,
  Map as MapGlyph,
  Maximize2,
  Minimize2,
  Minus,
  Monitor,
  Moon,
  OctagonX,
  PanelLeftOpen,
  PanelRightOpen,
  Pause,
  Percent,
  Pin,
  PinOff,
  Play,
  Plus,
  Power,
  RotateCcw,
  Route,
  ScrollText,
  Search,
  Server,
  Settings2,
  Shrink,
  SlidersHorizontal,
  Stethoscope,
  Sun,
  Table2,
  Thermometer,
  TriangleAlert,
  Undo2,
  UserPlus,
  Users,
  VolumeX,
  Wifi,
  WifiOff,
  X,
  Zap,
} from "lucide-react";

export const BrandIcon = Flame;

// Workspaces, in the order of the deck.
export const OverviewIcon = LayoutDashboard;
export const TrendsIcon = ChartLine;
export const AlarmsIcon = BellRing;
export const DiagnosisIcon = Stethoscope;
export const ControlIcon = SlidersHorizontal;
export const EngineerIcon = FlaskConical;
export const AccessIcon = KeyRound;
export const PlatformIcon = Server;

// The deck and its layers.
export const BackIcon = ChevronLeft;
export const OnwardIcon = ChevronRight;
export const MapIcon = MapGlyph;
export const SearchIcon = Search;
export const SettingsIcon = Settings2;
export const MaximiseIcon = Maximize2;
export const RestoreIcon = Minimize2;
export const PinIcon = Pin;
export const UnpinIcon = PinOff;
export const CloseIcon = X;

// Tiles and panes.
export const GripIcon = GripVertical;
export const FillIcon = Expand;
export const UnfillIcon = Shrink;
export const ShelveIcon = Minus;
export const TakeIcon = Plus;
export const TidyIcon = BrushCleaning;
export const BoardIcon = LayoutGrid;
export const FirstBoardIcon = Undo2;
export const UnfoldFirstIcon = PanelLeftOpen;
export const UnfoldSecondIcon = PanelRightOpen;
export const TableIcon = Table2;

// Session and appearance.
export const SignOutIcon = LogOut;
export const ThemeDarkIcon = Moon;
export const ThemeLightIcon = Sun;
export const ThemeSystemIcon = Monitor;

// The player of the recorded demo.
export const RecordedIcon = CircleDot;
export const ChooseIcon = ChevronDown;
export const FollowIcon = Route;
export const SourceIcon = CodeXml;

// The live connection to the gateway.
export const LiveIcon = Wifi;
export const OfflineIcon = WifiOff;
export const PendingIcon = LoaderCircle;

// Outcomes and severity.
export const OkIcon = CircleCheck;
export const DoneIcon = Check;
export const RefusedIcon = CircleX;
export const WarningIcon = TriangleAlert;
export const CriticalIcon = OctagonX;
export const InfoIcon = CircleAlert;

// The plant and the PLC.
export const PlcIcon = Activity;
export const EmergencyStopIcon = Hand;
export const PowerIcon = Zap;
export const PressureIcon = Gauge;
export const TemperatureIcon = Thermometer;
export const WaterIcon = Droplets;
export const FuelIcon = Flame;
export const EventsIcon = ClipboardList;
export const EfficiencyIcon = Percent;
export const EmissionsIcon = Leaf;
export const HealthIcon = HeartPulse;
export const ResetIcon = RotateCcw;
export const RunIcon = Play;
export const PauseIcon = Pause;
export const UnitIcon = Power;
export const HistoryIcon = History;

// People.
export const UsersIcon = Users;
export const NewUserIcon = UserPlus;
export const AuditIcon = ScrollText;

export const SilenceIcon = VolumeX;
