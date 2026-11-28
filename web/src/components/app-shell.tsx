"use client";

import { BookOpenText, MessageCircleQuestion, Search } from "lucide-react";

import { AskView } from "@/components/ask-view";
import { SearchView } from "@/components/search-view";
import { QuotaBanner, UnreachableBanner, WakingBanner } from "@/components/status-banners";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useHealth } from "@/hooks/use-health";

/** The three modes, plus the server and quota banners shared by all of them. */
export function AppShell() {
  const health = useHealth();

  return (
    <div className="space-y-6">
      <div className="space-y-3 empty:hidden">
        {health.waking ? <WakingBanner /> : null}
        {health.unreachable ? <UnreachableBanner /> : null}
        <QuotaBanner exhausted={health.quotaExhausted} resetsAt={health.quotaResetsAt} />
      </div>

      <Tabs defaultValue="ask">
        <TabsList className="mb-6">
          <TabsTrigger value="search">
            <Search /> Search
          </TabsTrigger>
          <TabsTrigger value="ask">
            <MessageCircleQuestion /> Ask
          </TabsTrigger>
          <TabsTrigger value="study">
            <BookOpenText /> Deep study
          </TabsTrigger>
        </TabsList>
        {/* Panels stay mounted (forceMount + hidden) so switching tabs keeps each answer. */}
        <TabsContent value="search" forceMount className="data-[state=inactive]:hidden">
          <SearchView />
        </TabsContent>
        <TabsContent value="ask" forceMount className="data-[state=inactive]:hidden">
          <AskView mode="chat" onQuotaExceeded={health.markQuotaExhausted} />
        </TabsContent>
        <TabsContent value="study" forceMount className="data-[state=inactive]:hidden">
          <AskView mode="agent" onQuotaExceeded={health.markQuotaExhausted} />
        </TabsContent>
      </Tabs>
    </div>
  );
}
