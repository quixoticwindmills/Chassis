import { Modal } from "../Modal";

export interface MatrixImportModalProps {
  importText: string;
  importFmt: "csv" | "tsv" | "jsonl";
  onImportTextChange: (v: string) => void;
  onImportFmtChange: (v: "csv" | "tsv" | "jsonl") => void;
  onClose: () => void;
  onImport: () => void | Promise<void>;
}

export function MatrixImportModal({ importText, importFmt, onImportTextChange, onImportFmtChange, onClose, onImport }: MatrixImportModalProps) {
  return (
    <Modal title="Import External Matrix Sheet" maxWidthClass="max-w-lg" onClose={onClose} contentClassName="rounded-xl border ch-divider p-5 space-y-4 text-xs" contentStyle={{ backgroundColor: "var(--ch-bg)" }}>
            <div className="flex gap-2">
              {(["csv", "tsv", "jsonl"] as const).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  onClick={() => onImportFmtChange(fmt)}
                  className={`px-2.5 py-1 rounded-lg uppercase font-mono ${
                    importFmt === fmt ? "ch-btn-primary" : "ch-btn"
                  }`}
                >
                  {fmt}
                </button>
              ))}
            </div>
            <textarea
              rows={6}
              value={importText}
              onChange={(e) => onImportTextChange(e.target.value)}
              placeholder="Paste CSV, TSV, or JSONL rows exported from Chassis..."
              className="w-full p-2.5 rounded-lg ch-btn font-mono"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => onClose()}
                className="px-3 py-1.5 rounded-lg ch-btn"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void onImport()}
                className="px-3.5 py-1.5 rounded-lg font-medium ch-btn-primary"
              >
                Import Rows
              </button>
            </div>
    </Modal>
  );
}
