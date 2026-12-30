export function tierBadgeClass(tier: string): string {
  if (tier === "core") return "ch-pill-ok";
  if (tier === "user") return "ch-pill-warn";
  return "ch-surface text-[var(--ch-muted)]";
}

export function formatDoctorCheck(c: string | Record<string, unknown>): string {
  if (typeof c === "string") return c;
  const name = String(c.name ?? c.check ?? "check");
  const passed = c.passed === true ? "PASS" : c.passed === false ? "FAIL" : "";
  const detail = c.detail ?? c.message ?? "";
  return [passed, name, detail ? String(detail) : ""].filter(Boolean).join(" · ");
}
