"use client";

import Image from "next/image";
import { useRef, useState } from "react";

import poster from "@/assets/film-poster.webp";

/**
 * The 30-second film. Nothing is downloaded until the reader presses play, and because they pressed it, it plays with
 * its sound. The browser's own controls take over from there; at the end the poster comes back.
 */
export function Film() {
  const video = useRef<HTMLVideoElement>(null);
  const [on, setOn] = useState(false);
  const play = () => {
    setOn(true);
    video.current?.focus();
    video.current?.play().catch(() => {}); // refused by the browser: its own controls are there to press
  };
  return (
    <div className="on-dark relative isolate aspect-video overflow-hidden rounded-[24px] sm:rounded-[40px]">
      <video
        ref={video}
        controls={on}
        playsInline
        preload="none"
        tabIndex={on ? 0 : -1}
        onEnded={() => {
          if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
          setOn(false);
        }}
        aria-label="A 30-second film about Ember: the logo beside the words Load, Stream, Cache, Built from scratch, On GPU, Sleep and Wake, over fire and mountains, with music and no speech."
        className="h-full w-full"
      >
        <source src="/film/ember-720.mp4" type="video/mp4" media="(max-width: 48rem)" />
        <source src="/film/ember-1080.mp4" type="video/mp4" />
      </video>
      {!on && (
        <button onClick={play} className="group absolute inset-0 text-left">
          <Image src={poster} alt="" fill unoptimized sizes="100vw" className="object-cover transition-transform duration-1000 ease-[cubic-bezier(0.2,0.8,0.2,1)] group-hover:scale-[1.03]" />
          <span className="absolute bottom-4 left-4 inline-flex items-center gap-3 rounded-full bg-ink py-2 pl-2 pr-5 font-medium text-paper transition-transform duration-200 group-hover:-translate-y-0.5 group-active:scale-[0.97] sm:bottom-8 sm:left-8 sm:py-2.5 sm:pl-2.5 sm:pr-6 sm:text-lg">
            <span className="grid h-9 w-9 place-items-center rounded-full bg-ember text-white sm:h-11 sm:w-11">
              <svg viewBox="0 0 16 16" className="ml-0.5 h-4 w-4 sm:h-5 sm:w-5" fill="currentColor" aria-hidden>
                <path d="M4 2.8v10.4c0 .6.7 1 1.2.7l8-5.2a.8.8 0 000-1.4l-8-5.2A.8.8 0 004 2.8z" />
              </svg>
            </span>
            Watch the film, 30 seconds
          </span>
        </button>
      )}
    </div>
  );
}
