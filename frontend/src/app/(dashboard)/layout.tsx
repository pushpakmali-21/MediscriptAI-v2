"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { fetchCurrentUser } from "@/lib/api";
import { useUserStore } from "@/store/useUserStore";

export default function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const {
    isAuthenticated,
    isAuthChecked,
    setAuth,
    setAuthChecked,
    setProfile,
  } = useUserStore();
  const router = useRouter();

  useEffect(() => {
    let cancelled = false;
    if (!isAuthChecked) {
      fetchCurrentUser().then((session) => {
        if (cancelled) return;
        if (session) {
          setAuth(true, session.user);
          setProfile(session.profile);
        } else {
          setAuth(false, null);
          setAuthChecked(true);
          router.replace("/login");
        }
      });
    } else if (!isAuthenticated) {
      router.replace("/login");
    }
    return () => {
      cancelled = true;
    };
  }, [
    isAuthenticated,
    isAuthChecked,
    router,
    setAuth,
    setAuthChecked,
    setProfile,
  ]);

  if (!isAuthChecked || !isAuthenticated) {
    return (
      <div className="flex-1 flex items-center justify-center min-h-[60vh]">
        <div className="w-8 h-8 border-4 border-border-light border-t-brand rounded-full animate-spin"></div>
      </div>
    );
  }

  return <>{children}</>;
}
