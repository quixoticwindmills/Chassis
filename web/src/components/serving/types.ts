export interface EngineJobItem {
  job_id?: string;
  id?: string;
  engine_id?: string;
  component?: string;
  status: string;
  stage?: string | null;
  progress?: number | null;
  message?: string | null;
  error?: string | null;
}

export interface BenchmarkRunItem {
  run_id: string;
  status: string;
  mode: string;
  profile_name: string;
  config_id: string | null;
}
