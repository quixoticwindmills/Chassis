import { Check } from "lucide-react";
import type { ApiRole, RunConfig } from "../../types/chassis";
import { Modal } from "../Modal";
import { ROLE_COLOR_TOKENS, roleColorToHex } from "../../utils/format";

export interface RoleEditorModalProps {
  roleForm: { isNew: boolean; role: ApiRole };
  roleFormError: string | null;
  roleFormEnabled: RunConfig[];
  onUpdateRoleForm: (patch: Partial<ApiRole>) => void;
  onClose: () => void;
  onSubmit: () => Promise<void>;
}

export function RoleEditorModal({
  roleForm,
  roleFormError,
  roleFormEnabled,
  onUpdateRoleForm,
  onClose,
  onSubmit,
}: RoleEditorModalProps) {
  return (
    <Modal ariaLabel={roleForm.isNew ? "New API Role" : `Edit API Role ${roleForm.role.id}`} maxWidthClass="max-w-md" onClose={onClose} contentClassName="ch-card rounded-xl p-5 space-y-3 text-xs" contentStyle={{ backgroundColor: "var(--ch-card)" }}>
    <form
      className="space-y-3 text-xs"
      onSubmit={(e) => {
        e.preventDefault();
        void onSubmit();
      }}
    >
      <h3 className="text-sm font-semibold">
        {roleForm.isNew ? "New API Role" : "Edit API Role"}
      </h3>
      {roleFormError && (
        <p role="alert" className="rounded-lg px-2.5 py-2 ch-pill-err">
          {roleFormError}
        </p>
      )}
      <label className="block space-y-1">
        <span className="text-[var(--ch-muted)]">ID</span>
        <input
          required
          disabled={!roleForm.isNew}
          value={roleForm.role.id}
          onChange={(e) =>
            onUpdateRoleForm({ id: e.target.value.trim().toLowerCase().replace(/\s+/g, "-") })
          }
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
        />
      </label>
      <label className="block space-y-1">
        <span className="text-[var(--ch-muted)]">Label</span>
        <input
          required
          value={roleForm.role.label}
          onChange={(e) => onUpdateRoleForm({ label: e.target.value })}
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
        />
      </label>
      <div className="space-y-1.5">
        <span className="text-[var(--ch-muted)]">Color</span>
        <div className="flex items-center gap-1.5 flex-wrap">
          {ROLE_COLOR_TOKENS.map((swatch) => {
            const selected = roleForm.role.color.toLowerCase() === swatch.id;
            return (
              <button
                key={swatch.id}
                type="button"
                title={swatch.label}
                aria-label={`Select color ${swatch.label}`}
                onClick={() => onUpdateRoleForm({ color: swatch.id })}
                className="w-6 h-6 rounded-full border-2 transition cursor-pointer"
                style={{
                  backgroundColor: swatch.cssVar,
                  borderColor: selected ? "var(--ch-fg)" : "transparent",
                }}
              />
            );
          })}
          <input
            type="color"
            aria-label="Custom role color"
            value={roleColorToHex(roleForm.role.color)}
            onChange={(e) => onUpdateRoleForm({ color: e.target.value })}
            className="w-8 h-6 rounded cursor-pointer bg-transparent"
            title="Custom hex color"
          />
        </div>
      </div>
      <label className="block space-y-1">
        <span className="text-[var(--ch-muted)]">Description</span>
        <input
          value={roleForm.role.desc}
          onChange={(e) => onUpdateRoleForm({ desc: e.target.value })}
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
        />
      </label>
      <label className="block space-y-1">
        <span className="text-[var(--ch-muted)]">Initial Config (optional)</span>
        <select
          value={roleForm.role.config_id ?? ""}
          onChange={(e) => onUpdateRoleForm({ config_id: e.target.value || null })}
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
        >
          <option value="">Unpinned</option>
          {roleFormEnabled.map((c) => (
            <option key={c.config_id} value={c.config_id}>
              {c.display_name || c.config_id}
            </option>
          ))}
        </select>
      </label>
      <div className="flex justify-end gap-2 pt-1">
        <button
          type="button"
          onClick={() => onClose()}
          className="px-3 py-1.5 rounded-lg ch-btn cursor-pointer"
        >
          Cancel
        </button>
        <button
          type="submit"
          className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium inline-flex items-center gap-1 cursor-pointer"
        >
          <Check className="w-3 h-3" /> Save Role
        </button>
      </div>
    </form>
    </Modal>
  );
}