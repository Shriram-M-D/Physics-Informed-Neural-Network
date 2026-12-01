import { create } from "zustand";

export type Section =
  | "guide"
  | "overview"
  | "map3d"
  | "temporal"
  | "hydro"
  | "rainfall"
  | "models"
  | "forecast"
  | "risk";

interface AppState {
  section: Section;
  setSection: (s: Section) => void;
  theme: "dark" | "light";
  toggleTheme: () => void;
  district: string | null;
  setDistrict: (d: string | null) => void;
  stationId: string | null;
  setStation: (id: string | null) => void;
  aquifer: string | null;
  setAquifer: (a: string | null) => void;
  model: string;
  setModel: (m: string) => void;
  quarter: string; // "01" | "05" | "08" | "11"
  setQuarter: (q: string) => void;
  year: number;
  setYear: (y: number) => void;
  colorBy: "depth" | "anomaly" | "trend" | "aquifer";
  setColorBy: (c: AppState["colorBy"]) => void;
}

export const useStore = create<AppState>((set) => ({
  section: "guide",
  setSection: (section) => set({ section }),
  theme: "dark",
  toggleTheme: () =>
    set((s) => {
      const theme = s.theme === "dark" ? "light" : "dark";
      const root = document.documentElement;
      root.classList.toggle("dark", theme === "dark");
      root.classList.toggle("light", theme === "light");
      return { theme };
    }),
  district: null,
  setDistrict: (district) => set({ district }),
  stationId: null,
  setStation: (stationId) => set({ stationId }),
  aquifer: null,
  setAquifer: (aquifer) => set({ aquifer }),
  model: "trackA_equal",
  setModel: (model) => set({ model }),
  quarter: "11",
  setQuarter: (quarter) => set({ quarter }),
  year: 2019,
  setYear: (year) => set({ year }),
  colorBy: "depth",
  setColorBy: (colorBy) => set({ colorBy }),
}));
