import type { EngineInstallJob } from "../../types/chassis";

export type EngineJobItem = EngineInstallJob & {
  id?: string;
  component?: string;
  progress?: number | null;
  message?: string | null;
};

export interface BenchmarkRunItem {
  run_id: string;
  status: string;
  mode: string;
  profile_name: string;
  config_id: string | null;
}
