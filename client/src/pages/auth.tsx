import React, { useState, useEffect } from 'react';
import { useLocation, useRoute } from 'wouter';
import { useForm } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { useMutation } from '@tanstack/react-query';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { X } from 'lucide-react';
import { signUpSchema, signInSchema, type SignUpData, type SignInData } from '@shared/schema';
import { authApi } from '@/lib/auth';
import { useAuth } from '@/hooks/use-auth';
import { useToast } from '@/hooks/use-toast';

const Auth: React.FC = () => {
  const [, params] = useRoute('/auth/:mode?');
  const [, setLocation] = useLocation();
  const { login } = useAuth();
  const { toast } = useToast();
  const [isSignUp, setIsSignUp] = useState(params?.mode === 'signup');
  const [selectedUserType, setSelectedUserType] = useState<'student' | 'alumni' | 'faculty'>('student');

  // Get user type from URL params
  useEffect(() => {
    const urlParams = new URLSearchParams(window.location.search);
    const userType = urlParams.get('userType') as 'student' | 'alumni' | 'admin';
    if (userType) {
      setSelectedUserType(userType === 'admin' ? 'faculty' : userType);
    }
  }, []);

  const signUpForm = useForm<SignUpData>({
    resolver: zodResolver(signUpSchema),
    defaultValues: {
      email: '',
      password: '',
      confirmPassword: '',
      firstName: '',
      lastName: '',
      userType: selectedUserType,
    }
  });

  const signInForm = useForm<SignInData>({
    resolver: zodResolver(signInSchema),
    defaultValues: {
      email: '',
      password: '',
    }
  });

  const signUpMutation = useMutation({
    mutationFn: authApi.signUp,
    onSuccess: (data) => {
      login(data.user, data.token);
      toast({
        title: "Success",
        description: "Account created successfully!",
      });
      
      // Redirect based on user type
      const dashboardPath = data.user.userType === 'faculty' ? '/dashboard/admin' : `/dashboard/${data.user.userType}`;
      setLocation(dashboardPath);
    },
    onError: (error: any) => {
      toast({
        title: "Error",
        description: error.message || "Failed to create account",
        variant: "destructive",
      });
    }
  });

  const signInMutation = useMutation({
    mutationFn: authApi.signIn,
    onSuccess: (data) => {
      login(data.user, data.token);
      toast({
        title: "Success",
        description: "Signed in successfully!",
      });
      
      // Redirect based on user type
      const dashboardPath = data.user.userType === 'faculty' ? '/dashboard/admin' : `/dashboard/${data.user.userType}`;
      setLocation(dashboardPath);
    },
    onError: (error: any) => {
      toast({
        title: "Error",
        description: error.message || "Failed to sign in",
        variant: "destructive",
      });
    }
  });

  const onSignUpSubmit = (data: SignUpData) => {
    signUpMutation.mutate(data);
  };

  const onSignInSubmit = (data: SignInData) => {
    signInMutation.mutate(data);
  };

  const handleClose = () => {
    setLocation('/');
  };

  const toggleMode = () => {
    setIsSignUp(!isSignUp);
    signUpForm.reset();
    signInForm.reset();
  };

  return (
    <div className="fixed inset-0 bg-black/50 backdrop-blur-sm z-50 flex items-center justify-center">
      <Card className="w-full max-w-md mx-4 transform scale-100 transition-all duration-300">
        <CardHeader>
          <div className="flex justify-between items-center">
            <CardTitle className="text-2xl font-bold text-slate-900">
              {isSignUp ? 'Create Account' : 'Sign In'}
            </CardTitle>
            <Button
              variant="ghost"
              size="icon"
              onClick={handleClose}
              data-testid="close-auth-modal"
            >
              <X size={20} />
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {isSignUp ? (
            <form onSubmit={signUpForm.handleSubmit(onSignUpSubmit)} className="space-y-6">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <Label htmlFor="firstName">First Name</Label>
                  <Input
                    id="firstName"
                    {...signUpForm.register('firstName')}
                    data-testid="input-firstname"
                    className="mt-2"
                  />
                  {signUpForm.formState.errors.firstName && (
                    <p className="text-red-500 text-sm mt-1">{signUpForm.formState.errors.firstName.message}</p>
                  )}
                </div>
                <div>
                  <Label htmlFor="lastName">Last Name</Label>
                  <Input
                    id="lastName"
                    {...signUpForm.register('lastName')}
                    data-testid="input-lastname"
                    className="mt-2"
                  />
                  {signUpForm.formState.errors.lastName && (
                    <p className="text-red-500 text-sm mt-1">{signUpForm.formState.errors.lastName.message}</p>
                  )}
                </div>
              </div>

              <div>
                <Label htmlFor="email">Email Address</Label>
                <Input
                  id="email"
                  type="email"
                  placeholder="your.name.22cse@kongu.edu"
                  {...signUpForm.register('email')}
                  data-testid="input-email"
                  className="mt-2"
                />
                <p className="text-xs text-slate-500 mt-1">Use your Kongu college email format</p>
                {signUpForm.formState.errors.email && (
                  <p className="text-red-500 text-sm mt-1">{signUpForm.formState.errors.email.message}</p>
                )}
              </div>

              <div>
                <Label htmlFor="userType">User Type</Label>
                <Select 
                  value={signUpForm.watch('userType')} 
                  onValueChange={(value: 'student' | 'alumni' | 'faculty') => {
                    signUpForm.setValue('userType', value);
                    setSelectedUserType(value);
                  }}
                >
                  <SelectTrigger className="mt-2" data-testid="select-usertype">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="student">Student</SelectItem>
                    <SelectItem value="alumni">Alumni</SelectItem>
                    <SelectItem value="faculty">Administrator</SelectItem>
                  </SelectContent>
                </Select>
                {signUpForm.formState.errors.userType && (
                  <p className="text-red-500 text-sm mt-1">{signUpForm.formState.errors.userType.message}</p>
                )}
              </div>

              <div>
                <Label htmlFor="password">Password</Label>
                <Input
                  id="password"
                  type="password"
                  {...signUpForm.register('password')}
                  data-testid="input-password"
                  className="mt-2"
                />
                {signUpForm.formState.errors.password && (
                  <p className="text-red-500 text-sm mt-1">{signUpForm.formState.errors.password.message}</p>
                )}
              </div>

              <div>
                <Label htmlFor="confirmPassword">Confirm Password</Label>
                <Input
                  id="confirmPassword"
                  type="password"
                  {...signUpForm.register('confirmPassword')}
                  data-testid="input-confirmpassword"
                  className="mt-2"
                />
                {signUpForm.formState.errors.confirmPassword && (
                  <p className="text-red-500 text-sm mt-1">{signUpForm.formState.errors.confirmPassword.message}</p>
                )}
              </div>

              <Button
                type="submit"
                className="w-full bg-gradient-to-r from-blue-600 to-green-600 text-white hover:from-blue-700 hover:to-green-700 transform hover:scale-105 transition-all"
                disabled={signUpMutation.isPending}
                data-testid="button-signup"
              >
                {signUpMutation.isPending ? 'Creating Account...' : 'Create Account'}
              </Button>
            </form>
          ) : (
            <form onSubmit={signInForm.handleSubmit(onSignInSubmit)} className="space-y-6">
              <div>
                <Label htmlFor="email">Email Address</Label>
                <Input
                  id="email"
                  type="email"
                  placeholder="your.name.22cse@kongu.edu"
                  {...signInForm.register('email')}
                  data-testid="input-signin-email"
                  className="mt-2"
                />
                <p className="text-xs text-slate-500 mt-1">Use your Kongu college email format</p>
                {signInForm.formState.errors.email && (
                  <p className="text-red-500 text-sm mt-1">{signInForm.formState.errors.email.message}</p>
                )}
              </div>

              <div>
                <Label htmlFor="password">Password</Label>
                <Input
                  id="password"
                  type="password"
                  {...signInForm.register('password')}
                  data-testid="input-signin-password"
                  className="mt-2"
                />
                {signInForm.formState.errors.password && (
                  <p className="text-red-500 text-sm mt-1">{signInForm.formState.errors.password.message}</p>
                )}
              </div>

              <div className="flex items-center justify-between">
                <label className="flex items-center">
                  <input type="checkbox" className="rounded border-slate-300" />
                  <span className="ml-2 text-sm text-slate-600">Remember me</span>
                </label>
                <a href="#" className="text-sm text-blue-600 hover:text-blue-700">Forgot password?</a>
              </div>

              <Button
                type="submit"
                className="w-full bg-gradient-to-r from-blue-600 to-green-600 text-white hover:from-blue-700 hover:to-green-700 transform hover:scale-105 transition-all"
                disabled={signInMutation.isPending}
                data-testid="button-signin"
              >
                {signInMutation.isPending ? 'Signing In...' : 'Sign In'}
              </Button>
            </form>
          )}

          <div className="mt-6 text-center">
            <p className="text-slate-600">
              {isSignUp ? 'Already have an account?' : "Don't have an account?"}
              <Button
                variant="link"
                onClick={toggleMode}
                data-testid="toggle-auth-mode"
                className="text-blue-600 hover:text-blue-700 font-semibold ml-1"
              >
                {isSignUp ? 'Sign in' : 'Sign up'}
              </Button>
            </p>
          </div>
        </CardContent>
      </Card>
    </div>
  );
};

export default Auth;
