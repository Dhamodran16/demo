import { apiRequest } from './queryClient';
import { SignInData, SignUpData, User } from '@shared/schema';

export interface AuthResponse {
  user: User;
  token: string;
  message: string;
}

export const authApi = {
  signUp: async (data: SignUpData): Promise<AuthResponse> => {
    const response = await apiRequest('POST', '/api/auth/signup', data);
    return response.json();
  },

  signIn: async (data: SignInData): Promise<AuthResponse> => {
    const response = await apiRequest('POST', '/api/auth/signin', data);
    return response.json();
  },

  getToken: (): string | null => {
    return localStorage.getItem('auth_token');
  },

  setToken: (token: string): void => {
    localStorage.setItem('auth_token', token);
  },

  removeToken: (): void => {
    localStorage.removeItem('auth_token');
  },

  getUser: (): User | null => {
    const userStr = localStorage.getItem('auth_user');
    return userStr ? JSON.parse(userStr) : null;
  },

  setUser: (user: User): void => {
    localStorage.setItem('auth_user', JSON.stringify(user));
  },

  removeUser: (): void => {
    localStorage.removeItem('auth_user');
  },

  logout: (): void => {
    localStorage.removeItem('auth_token');
    localStorage.removeItem('auth_user');
  }
};
