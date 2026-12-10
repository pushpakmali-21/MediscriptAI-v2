import { create } from "zustand";

export interface UserProfile {
  name: string;
  age: string;
  weight: string;
  allergies: string[];
  chronicConditions: string[];
  currentMedicines: string[];
  pregnancyFlag?: boolean;
  lactationFlag?: boolean;
  updatedAt?: string | null;
}

export interface AuthUserInfo {
  id: string;
  email: string;
  name: string;
  role: string;
}

interface UserState {
  isAuthenticated: boolean;
  isAuthChecked: boolean;
  user: AuthUserInfo | null;
  profile: UserProfile | null;
  language: string;
  theme: "light" | "dark" | "system";
  setAuth: (status: boolean, user?: AuthUserInfo | null) => void;
  setAuthChecked: (checked: boolean) => void;
  setProfile: (profile: UserProfile | null) => void;
  setLanguage: (lang: string) => void;
  setTheme: (theme: "light" | "dark" | "system") => void;
  logout: () => void;
}

// Stored strictly in memory (never in localStorage) — session state comes from
// HttpOnly/Secure/SameSite=Lax cookies via /api/v1/auth/me.
export const useUserStore = create<UserState>((set) => ({
  isAuthenticated: false,
  isAuthChecked: false,
  user: null,
  profile: null,
  language: "en",
  theme: "system",
  setAuth: (status, user = null) =>
    set((state) => ({
      isAuthenticated: status,
      isAuthChecked: true,
      user: status ? (user ?? state.user) : null,
    })),
  setAuthChecked: (checked) => set({ isAuthChecked: checked }),
  setProfile: (profile) => set({ profile }),
  setLanguage: (lang) => set({ language: lang }),
  setTheme: (theme) => set({ theme }),
  logout: () =>
    set({
      isAuthenticated: false,
      isAuthChecked: true,
      user: null,
      profile: null,
    }),
}));
