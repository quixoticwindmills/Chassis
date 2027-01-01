import { useState } from "react";
import { api } from "../../api/client";
import { Modal } from "../Modal";
import type { MatrixRow, ModelArtifact, ModelFamily } from "../../types/chassis";
import { fmtGiB } from "../../utils/format";

export interface BenchmarkDetailModalProps {
  row: MatrixRow;
  families: ModelFamily[];
  resolveRowVariant: (r: MatrixRow) => { variant: ModelArtifact; family_id: string; sha: string } | undefined;
  onClose: () => void;
  onOpenFamily: (familyId: string) => void;
  onApplyRecipeAsConfig: (recipe: import("../../types/chassis").ChassisRecipe, matchedArtifact: ModelArtifact, family?: ModelFamily) => Promise<void>;
  onCopyTsv: () => void | Promise<void>;
  onToast: (msg: string) => void;
}

export function BenchmarkDetailModal({ row, families, resolveRowVariant, onClose, onOpenFamily, onApplyRecipeAsConfig, onCopyTsv, onToast }: BenchmarkDetailModalProps) {
  const [applyingRecipe, setApplyingRecipe] = useState(false);
  return (
    <Modal title={String(row.model ?? "—") + " · " + String(row.quant ?? "")} subtitle={String(row.engine ?? "") + " · " + String(row.gpu ?? "")} maxWidthClass="max-w-xl" onClose={onClose} contentClassName="rounded-xl border ch-divider p-5 space-y-4 text-xs" contentStyle={{ backgroundColor: "var(--ch-bg)" }}>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 tnum font-mono">
              <div className="ch-surface rounded-lg p-3">
                <div className="font-sans text-[var(--ch-muted)]">Decode</div>
                <div className="text-sm font-semibold mt-0.5">
                  {row.decode_tps ? `${Number(row.decode_tps).toFixed(1)} tok/s` : "—"}
                </div>
              </div>
              <div className="ch-surface rounded-lg p-3">
                <div className="font-sans text-[var(--ch-muted)]">Prefill</div>
                <div className="text-sm font-semibold mt-0.5">
                  {row.prefill_tps ? `${Math.round(Number(row.prefill_tps))} tok/s` : "—"}
                </div>
              </div>
              <div className="ch-surface rounded-lg p-3">
                <div className="font-sans text-[var(--ch-muted)]">Peak VRAM</div>
                <div className="text-sm font-semibold mt-0.5">
                  {row.peak_vram_mib ? `${fmtGiB(Number(row.peak_vram_mib))} GB` : "—"}
                </div>
              </div>
              <div className="ch-surface rounded-lg p-3">
                <div className="font-sans text-[var(--ch-muted)]">Efficiency</div>
                <div className="text-sm font-semibold mt-0.5">
                  {row.toks_per_watt ? `${Number(row.toks_per_watt).toFixed(2)} tok/s/W` : "—"}
                </div>
              </div>
            </div>
            <div className="text-[var(--ch-muted)] space-y-1">
              <div>
                Context: <code>{String(row.n_ctx ?? "—")}</code> · KV:{" "}
                <code>{String(row.kv_quant ?? "—")}</code> · Offload:{" "}
                <code>{String(row.offload_mode ?? "—")}</code>
              </div>
              <div>
                Quality shortcuts: <code>{String(row.quality_shortcuts || "none")}</code>
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t ch-divider">
              {(() => {
                const resolved = resolveRowVariant(row);
                const fam = resolved
                  ? families.find((f) => f.family_id === resolved.family_id)
                  : families.find((f) => f.name.toLowerCase() === String(row.model ?? "").toLowerCase());
                const matchedVariant =
                  resolved?.variant ??
                  fam?.variants.find(
                    (v) =>
                      row.quant &&
                      (v.quant ?? "").toLowerCase() === String(row.quant).toLowerCase(),
                  ) ?? fam?.variants[0];
                return (
                  <>
                    {fam ? (
                      <button
                        type="button"
                        onClick={() => {
                          onClose();
                          onOpenFamily(fam.family_id);
                        }}
                        className="underline"
                        style={{ color: "var(--ch-accent)" }}
                      >
                        Open Model Page →
                      </button>
                    ) : (
                      <span />
                    )}
                    <div className="flex items-center gap-2">
                      {matchedVariant && (
                        <button
                          type="button"
                          disabled={applyingRecipe}
                          onClick={async () => {
                            setApplyingRecipe(true);
                            try {
                              const recipe = await api.buildRecipeFromRow(row);
                              await onApplyRecipeAsConfig(recipe, matchedVariant, fam);
                              onClose();
                            } catch (err) {
                              onToast(
                                `Apply recipe failed: ${err instanceof Error ? err.message : String(err)}`,
                              );
                            } finally {
                              setApplyingRecipe(false);
                            }
                          }}
                          className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium"
                        >
                          {applyingRecipe ? "Applying..." : "Apply as Config"}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          onCopyTsv();
                          onClose();
                        }}
                        className="px-3 py-1.5 rounded-lg ch-btn"
                      >
                        Copy TSV
                      </button>
                    </div>
                  </>
                );
              })()}
            </div>
    </Modal>
  );
}
