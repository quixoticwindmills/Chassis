interface DashedBorderProps {
  radius?: number;
}

export function DashedBorder({ radius = 8 }: DashedBorderProps) {
  return (
    <svg
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 w-full h-full overflow-visible"
    >
      <rect
        x="1"
        y="1"
        rx={radius}
        ry={radius}
        fill="none"
        strokeWidth="1.25"
        strokeDasharray="10 6"
        strokeLinecap="round"
        className="ch-empty-slot-stroke"
        style={{ width: "calc(100% - 2px)", height: "calc(100% - 2px)" }}
      />
    </svg>
  );
}
