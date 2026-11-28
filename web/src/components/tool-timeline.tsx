import { BookOpen, GitBranch, Loader2, Search, TriangleAlert } from "lucide-react";

import type { ToolStep } from "@/lib/types";

const TOOLS: Record<string, { label: string; icon: typeof Search }> = {
  search_passages: { label: "Searched the wisdom books", icon: Search },
  lookup_reference: { label: "Looked up a reference", icon: BookOpen },
  cross_references: { label: "Followed cross references", icon: GitBranch },
};

function describe(step: ToolStep): string {
  const args = step.arguments;
  const main = args.query ?? args.reference;
  return typeof main === "string" ? `“${main}”` : "";
}

/** Deep study: each tool call the agent made, with its short result. */
export function ToolTimeline({ steps, running }: { steps: ToolStep[]; running: boolean }) {
  if (steps.length === 0 && !running) return null;
  return (
    <section aria-label="Research steps" className="mb-6">
      <ol className="relative space-y-3 border-l pl-5">
        {steps.map((step, i) => {
          const tool = TOOLS[step.name] ?? { label: step.name, icon: Search };
          const Icon = step.isError ? TriangleAlert : tool.icon;
          return (
            <li key={i} className="relative">
              <span className="absolute top-0.5 -left-[1.95rem] flex size-6 items-center justify-center rounded-full border bg-background">
                <Icon className="size-3.5" aria-hidden />
              </span>
              <p className="text-sm font-medium">
                {tool.label} <span className="font-normal text-muted-foreground">{describe(step)}</span>
              </p>
              <p className="text-xs text-muted-foreground">
                {step.summary ?? (
                  <span className="inline-flex items-center gap-1">
                    <Loader2 className="size-3 animate-spin" aria-hidden /> working…
                  </span>
                )}
              </p>
            </li>
          );
        })}
        {running && steps.every((s) => s.summary !== undefined) ? (
          <li className="relative text-sm text-muted-foreground">
            <span className="absolute top-0.5 -left-[1.95rem] flex size-6 items-center justify-center rounded-full border bg-background">
              <Loader2 className="size-3.5 animate-spin" aria-hidden />
            </span>
            Thinking…
          </li>
        ) : null}
      </ol>
    </section>
  );
}
