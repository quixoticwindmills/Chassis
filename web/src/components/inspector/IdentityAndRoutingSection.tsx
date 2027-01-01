import type { Dispatch, SetStateAction } from "react";
import { Check } from "lucide-react";
import type { ApiRole, RunConfig } from "../../types/chassis";
import { findRoleByTag, resolveRoleColor } from "../../utils/format";

export interface IdentityAndRoutingSectionProps {
  draft: RunConfig;
  setDraft: Dispatch<SetStateAction<RunConfig | null>>;
  apiRoles: ApiRole[];
  suggestedTags: string[];
  tagInput: string;
  setTagInput: (value: string) => void;
  onPinToRole: (roleId: string, configId: string) => Promise<void>;
  onUnpinRole?: (roleId: string) => Promise<void>;
  onToast: (msg: string) => void;
}

export function IdentityAndRoutingSection({
  draft,
  setDraft,
  apiRoles,
  suggestedTags,
  tagInput,
  setTagInput,
  onPinToRole,
  onUnpinRole,
  onToast,
}: IdentityAndRoutingSectionProps) {
  const tags = draft.tags ?? [];
  const commitTag = (raw: string) => {
    const incoming = raw
      .split(/[,\s]+/)
      .map((part) => part.trim())
      .filter(Boolean);
    if (incoming.length > 0) {
      const nextTags = [...tags];
      for (const tag of incoming) {
        if (!nextTags.some((existing) => existing.toLowerCase() === tag.toLowerCase())) {
          nextTags.push(tag);
        }
      }
      if (nextTags.length !== tags.length) {
        setDraft({ ...draft, tags: nextTags });
      }
    }
    setTagInput("");
  };

  return (
    <div className="space-y-3.5">
      <label className="block space-y-1">
        <span className="text-[var(--ch-muted)]">Display Name</span>
        <input
          type="text"
          value={draft.display_name ?? ""}
          placeholder={draft.config_id}
          onChange={(event) =>
            setDraft({ ...draft, display_name: event.target.value || null })
          }
          className="w-full px-2.5 py-1.5 rounded-lg ch-btn"
        />
      </label>

      <div className="space-y-1.5">
        <span className="text-[var(--ch-muted)]">Tags</span>
        <div className="flex flex-wrap gap-1.5 items-center">
          {tags.map((tag) => {
            const role = findRoleByTag(apiRoles, tag);
            const color = role ? resolveRoleColor(role.color) : null;
            return (
              <span
                key={tag}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs font-mono border"
                style={
                  color
                    ? {
                        borderColor: `color-mix(in srgb, ${color} 45%, transparent)`,
                        backgroundColor: `color-mix(in srgb, ${color} 8%, transparent)`,
                        color,
                      }
                    : { borderColor: "var(--ch-border)", color: "var(--ch-muted)" }
                }
              >
                {tag}
                <button
                  type="button"
                  aria-label={`Remove tag ${tag}`}
                  onClick={() => setDraft({ ...draft, tags: tags.filter((item) => item !== tag) })}
                >
                  ×
                </button>
              </span>
            );
          })}
          <input
            type="text"
            value={tagInput}
            placeholder="Add tag"
            onChange={(event) => {
              const value = event.target.value;
              if (value.endsWith(",") || value.endsWith(" ")) commitTag(value);
              else setTagInput(value);
            }}
            onBlur={() => {
              if (tagInput.trim()) commitTag(tagInput);
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === ",") {
                event.preventDefault();
                commitTag(tagInput);
              }
            }}
            className="px-2 py-1 rounded-lg ch-btn min-w-32"
          />
        </div>
        <div className="flex flex-wrap gap-1">
          {suggestedTags
            .filter(
              (tag) => !tags.some((existing) => existing.toLowerCase() === tag.toLowerCase()),
            )
            .map((tag) => (
              <button
                key={tag}
                type="button"
                onClick={() => setDraft({ ...draft, tags: [...tags, tag] })}
                className="px-2 py-0.5 rounded-md text-xs font-mono border ch-btn-ghost"
                style={{ borderColor: "var(--ch-border)" }}
              >
                + {tag}
              </button>
            ))}
        </div>
      </div>

      <div className="space-y-1.5 pt-1 border-t ch-divider">
        <span className="text-[var(--ch-muted)]">API Roles using this Config</span>
        {apiRoles.length === 0 && (
          <div className="text-[var(--ch-muted)]">No API Roles defined yet.</div>
        )}
        {apiRoles.map((role) => {
          const pinned = role.config_id === draft.config_id;
          const color = resolveRoleColor(role.color);
          return (
            <div key={role.id} className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-2 min-w-0">
                <span className="w-1 h-4 rounded-full shrink-0" style={{ backgroundColor: color }} />
                <span>{role.label}</span>
                <code className="text-[var(--ch-muted)] truncate">{role.id}</code>
              </span>
              <button
                type="button"
                onClick={async () => {
                  try {
                    await (pinned && onUnpinRole
                      ? onUnpinRole(role.id)
                      : onPinToRole(role.id, draft.config_id));
                  } catch (error) {
                    onToast(
                      `${pinned ? "Unpin" : "Pin"} failed: ${error instanceof Error ? error.message : String(error)}`,
                    );
                  }
                }}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ${pinned ? "ch-pill-ok font-semibold" : "ch-btn"}`}
              >
                {pinned && <Check className="w-3.5 h-3.5" />}
                {pinned ? "Pinned" : "Pin"}
              </button>
            </div>
          );
        })}
      </div>

      <label className="flex items-start gap-2 pt-1 border-t ch-divider">
        <input
          type="checkbox"
          checked={draft.expose_in_api}
          onChange={(event) => setDraft({ ...draft, expose_in_api: event.target.checked })}
          className="mt-0.5"
        />
        <span>
          <span>Expose directly in <code>/v1/models</code></span>
          <br />
          <span className="text-[var(--ch-muted)]">
            API Roles are always listed. Raw Configs are unlisted by default and callable by ID.
          </span>
        </span>
      </label>
    </div>
  );
}
