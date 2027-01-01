import type { CSSProperties } from "react";
import type { ApiRole } from "../types/chassis";
import { findRoleByTag, resolveRoleColor } from "../utils/format";

export interface TagPillProps {
  tag: string;
  roles: ApiRole[];
  size?: "xs" | "sm" | "md";
  active?: boolean;
  mutedWhenInactive?: boolean;
  onClick?: () => void;
  onRemove?: () => void;
  title?: string;
  className?: string;
}

const SIZE_CLASSES: Record<NonNullable<TagPillProps["size"]>, string> = {
  xs: "px-1.5 py-0.5 text-[10px]",
  sm: "px-1.5 py-0.5 text-[11px]",
  md: "px-2 py-0.5 text-xs",
};

export function TagPill({
  tag,
  roles,
  size = "sm",
  active,
  mutedWhenInactive = false,
  onClick,
  onRemove,
  title,
  className = "",
}: TagPillProps) {
  const matched = findRoleByTag(roles, tag);
  const color = matched ? resolveRoleColor(matched.color) : null;

  let style: CSSProperties | undefined;
  let extraClass = "";

  if (active) {
    if (color) {
      style = {
        borderColor: `color-mix(in srgb, ${color} 65%, transparent)`,
        backgroundColor: `color-mix(in srgb, ${color} 16%, var(--ch-card))`,
        color,
      };
    } else {
      style = {
        borderColor: "color-mix(in srgb, var(--ch-accent) 55%, var(--ch-border))",
      };
      extraClass = "ch-card text-[var(--ch-fg)]";
    }
  } else if (color) {
    style = mutedWhenInactive
      ? {
          borderColor: `color-mix(in srgb, ${color} 34%, transparent)`,
          color: "var(--ch-muted)",
        }
      : {
          borderColor: `color-mix(in srgb, ${color} 45%, transparent)`,
          backgroundColor: `color-mix(in srgb, ${color} 8%, transparent)`,
          color,
        };
  } else {
    style = {
      borderColor: "var(--ch-border)",
      color: "var(--ch-muted)",
    };
    if (mutedWhenInactive) {
      extraClass = "hover:text-[var(--ch-fg)]";
    }
  }

  const baseClass = `inline-flex items-center gap-1 rounded-[4px] font-mono border transition whitespace-nowrap shrink-0 ${SIZE_CLASSES[size]} ${extraClass} ${className}`.trim();

  if (onClick && !onRemove) {
    return (
      <button
        type="button"
        onClick={onClick}
        className={`${baseClass} cursor-pointer hover:brightness-110`}
        style={style}
        title={title}
      >
        {tag}
      </button>
    );
  }

  return (
    <span className={baseClass} style={style} title={title}>
      {tag}
      {onRemove && (
        <button
          type="button"
          aria-label={`Remove tag ${tag}`}
          onClick={onRemove}
          className="cursor-pointer hover:opacity-80"
        >
          ×
        </button>
      )}
    </span>
  );
}
