import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import nextConfig from '../../next.config';
import { useUserStore } from '@/store/useUserStore';
import { getApiBaseUrl, fetchCurrentUser, fetchDocumentHistory, fetchDocumentDetail } from '@/lib/api';
import LoginPage from '@/app/(auth)/login/page';
import RegisterPage from '@/app/(auth)/register/page';
import PrivacyPage from '@/app/privacy/page';
import TermsPage from '@/app/terms/page';

vi.mock('next/navigation', () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
  }),
}));

describe('Phase 1 Frontend Security & Legal Compliance', () => {
  beforeEach(() => {
    localStorage.clear();
    useUserStore.getState().logout();
    vi.restoreAllMocks();
  });

  it('sets CSP with frame-ancestors none, X-Content-Type-Options, and Referrer-Policy', async () => {
    const headerRules = await nextConfig.headers!();
    expect(headerRules.length).toBeGreaterThan(0);
    const headers = headerRules[0].headers;
    const byKey = Object.fromEntries(headers.map((h) => [h.key, h.value]));

    expect(byKey['Content-Security-Policy']).toContain("frame-ancestors 'none'");
    expect(byKey['X-Content-Type-Options']).toBe('nosniff');
    expect(byKey['Referrer-Policy']).toBe('strict-origin-when-cross-origin');
    expect(byKey['X-Frame-Options']).toBe('DENY');
  });

  it('does not persist tokens or auth state in localStorage', () => {
    useUserStore.getState().setAuth(true, {
      id: 'u1',
      email: 'user@example.com',
      name: 'User',
      role: 'user',
    });
    expect(localStorage.getItem('mediscript-user-storage')).toBeNull();
    expect(localStorage.length).toBe(0);
  });

  it('wires login form to real /api/v1/auth/login with credentials include', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        user: { id: 'u1', email: 'test@example.com', name: 'Test', role: 'user' },
        profile: {
          name: 'Test',
          age: '',
          weight: '',
          allergies: [],
          chronic_conditions: [],
          current_medications: [],
          pregnancy_flag: false,
        },
      }),
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<LoginPage />);
    fireEvent.change(screen.getByLabelText(/Email address/i), {
      target: { value: 'test@example.com' },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: 'StrongPass123!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Sign in/i }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toContain('/v1/auth/login');
    expect(init.credentials).toBe('include');
    expect(JSON.parse(init.body)).toEqual({
      email: 'test@example.com',
      password: 'StrongPass123!',
    });
  });

  it('wires register form to real /api/v1/auth/register with credentials include', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        user: { id: 'u2', email: 'new@example.com', name: 'New User', role: 'user' },
        profile: {
          name: 'New User',
          age: '',
          weight: '',
          allergies: [],
          chronic_conditions: [],
          current_medications: [],
          pregnancy_flag: false,
        },
      }),
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<RegisterPage />);
    fireEvent.change(screen.getByLabelText(/Full name/i), {
      target: { value: 'New User' },
    });
    fireEvent.change(screen.getByLabelText(/Email address/i), {
      target: { value: 'new@example.com' },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: 'StrongPass123!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Create account/i }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toContain('/v1/auth/register');
    expect(init.credentials).toBe('include');
  });

  it('privacy and terms pages document D2 storage, local processing, Gemini consent, and DPDP Act', () => {
    const { unmount } = render(<PrivacyPage />);
    expect(screen.getByText(/educational explanation tool/i)).toBeInTheDocument();
    expect(screen.getByText(/Digital Personal Data Protection Act, 2023/i)).toBeInTheDocument();
    expect(screen.getByText(/explicit per-request consent/i)).toBeInTheDocument();
    expect(screen.getByText(/30 days/i)).toBeInTheDocument();
    unmount();

    render(<TermsPage />);
    expect(screen.getByText(/not a medical device/i)).toBeInTheDocument();
    expect(screen.getByText(/explicit per-request consent/i)).toBeInTheDocument();
    expect(screen.getAllByText(/DPDP Act/i).length).toBeGreaterThan(0);
  });

  it('aligns loopback API hostname with current page hostname for SameSite=Lax cookies', async () => {
    const origEnv = process.env.NEXT_PUBLIC_API_URL;
    const origLocation = window.location;
    try {
      vi.resetModules();
      process.env.NEXT_PUBLIC_API_URL = 'http://127.0.0.1:8000/api';
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: { ...origLocation, hostname: 'localhost' },
      });
      const modLocalhost = await import('@/lib/api');
      expect(modLocalhost.getApiBaseUrl()).toBe('http://localhost:8000/api');

      vi.resetModules();
      process.env.NEXT_PUBLIC_API_URL = 'http://localhost:8000/api';
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: { ...origLocation, hostname: '127.0.0.1' },
      });
      const modLoopback = await import('@/lib/api');
      expect(modLoopback.getApiBaseUrl()).toBe('http://127.0.0.1:8000/api');

      vi.resetModules();
      process.env.NEXT_PUBLIC_API_URL = 'https://mediscript.example.com/api';
      const modProd = await import('@/lib/api');
      expect(modProd.getApiBaseUrl()).toBe('https://mediscript.example.com/api');
    } finally {
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: origLocation,
      });
      if (origEnv === undefined) {
        delete process.env.NEXT_PUBLIC_API_URL;
      } else {
        process.env.NEXT_PUBLIC_API_URL = origEnv;
      }
      expect(typeof getApiBaseUrl()).toBe('string');
    }
  });

  it('keeps user unauthenticated and displays error when login succeeds but session cookie check fails', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          user: { id: 'u1', email: 'test@example.com', name: 'Test', role: 'user' },
        }),
      })
      .mockResolvedValue({
        ok: false,
        status: 401,
        json: async () => ({ detail: 'Authentication required.' }),
      });
    vi.stubGlobal('fetch', fetchMock);

    render(<LoginPage />);
    fireEvent.change(screen.getByLabelText(/Email address/i), {
      target: { value: 'test@example.com' },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: 'StrongPass123!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Sign in/i }));

    await waitFor(() =>
      expect(screen.getByRole('alert')).toHaveTextContent(/did not retain the session cookie/i),
    );
    expect(useUserStore.getState().isAuthenticated).toBe(false);
    expect(useUserStore.getState().user).toBeNull();
  });

  it('deduplicates concurrent /v1/auth/refresh and /v1/auth/me calls on 401', async () => {
    let refreshed = false;
    let refreshCount = 0;
    let meCount = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/v1/auth/refresh')) {
        refreshCount += 1;
        await new Promise((r) => setTimeout(r, 15));
        refreshed = true;
        return {
          ok: true,
          status: 200,
          json: async () => ({ status: 'refreshed' }),
        };
      }
      if (url.endsWith('/v1/auth/me')) {
        meCount += 1;
        if (!refreshed) {
          return { ok: false, status: 401, json: async () => ({ detail: 'Authentication required.' }) };
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({
            user: { id: 'u1', email: 'test@example.com', name: 'Test', role: 'user' },
            profile: { name: 'Test' },
          }),
        };
      }
      if (!refreshed) {
        return { ok: false, status: 401, json: async () => ({ detail: 'Authentication required.' }) };
      }
      if (url.endsWith('/v1/documents')) {
        return { ok: true, status: 200, json: async () => ({ documents: [] }) };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({ document: { id: 'doc1' }, chat_history: [] }),
      };
    });
    vi.stubGlobal('fetch', fetchMock);

    const [docs, detail] = await Promise.all([
      fetchDocumentHistory(),
      fetchDocumentDetail('doc1'),
    ]);
    expect(docs).toEqual([]);
    expect(detail.document.id).toBe('doc1');
    expect(refreshCount).toBe(1);

    refreshed = false;
    refreshCount = 0;
    meCount = 0;
    const [s1, s2] = await Promise.all([fetchCurrentUser(), fetchCurrentUser()]);
    expect(s1?.user.email).toBe('test@example.com');
    expect(s2?.user.email).toBe('test@example.com');
    expect(meCount).toBe(2);
    expect(refreshCount).toBe(1);
  });
});
