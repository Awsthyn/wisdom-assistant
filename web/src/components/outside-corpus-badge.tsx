import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

/** Marks texts from outside the five wisdom books (agent cross references, search). */
export function OutsideCorpusBadge({ className }: { className?: string }) {
  return (
    <Badge
      variant="outline"
      className={cn(
        "border-amber-500/40 bg-amber-50 font-sans text-[0.7rem] font-normal text-amber-900 dark:bg-amber-950/40 dark:text-amber-200",
        className,
      )}
    >
      cross reference · outside the wisdom corpus
    </Badge>
  );
}
