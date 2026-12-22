import Image, { type StaticImageData } from "next/image";

/** A scene behind text: fills its (relative) parent. The files are already small WebP, so they are served as they are. */
export function Art({ src, className = "", eager = false }: { src: StaticImageData; className?: string; eager?: boolean }) {
  return (
    <Image src={src} alt="" fill unoptimized sizes="100vw" loading={eager ? "eager" : "lazy"} fetchPriority={eager ? "high" : undefined} className={`object-cover ${className}`} />
  );
}

/** Sparks rising, as in the video (CSS only; still, and hidden, with reduced motion). Fixed values: the page is prerendered. */
export function Sparks({ n = 16 }: { n?: number }) {
  return (
    <span className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden>
      {Array.from({ length: n }, (_, i) => (
        <i
          key={i}
          className="spark"
          style={{ left: `${(i * 61 + 7) % 100}%`, "--size": `${2 + ((i * 7) % 5)}px`, "--time": `${9 + ((i * 5) % 9)}s`, "--wait": `${-((i * 37) % 17)}s` } as React.CSSProperties}
        />
      ))}
    </span>
  );
}
