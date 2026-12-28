import { preview, size } from "@/lib/preview";

export const alt = "Ember, the local engine for agents";
export const contentType = "image/png";
export { size };

export default function OpengraphImage() {
  return preview("The local engine for agents", "It reads a prompt once, and says why when something goes wrong");
}
