import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import nextConfig from '../../next.config';
import { useUserStore } from '@/store/useUserStore';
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
});
