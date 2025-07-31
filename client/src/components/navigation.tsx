import React from 'react';
import { Link } from 'wouter';
import { Button } from '@/components/ui/button';
import { Network } from 'lucide-react';

interface NavigationProps {
  onSignInClick: () => void;
  onSignUpClick: () => void;
}

const Navigation: React.FC<NavigationProps> = ({ onSignInClick, onSignUpClick }) => {
  return (
    <nav className="fixed top-0 w-full bg-white/90 backdrop-blur-sm border-b border-slate-200 z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex justify-between items-center h-16">
          <div className="flex items-center space-x-2">
            <div className="w-10 h-10 bg-gradient-to-r from-blue-600 to-green-600 rounded-lg flex items-center justify-center">
              <Network className="text-white" size={20} />
            </div>
            <span className="text-2xl font-bold text-slate-900">Infranet</span>
          </div>
          <div className="flex items-center space-x-4">
            <Button
              variant="ghost"
              onClick={onSignInClick}
              data-testid="nav-signin"
              className="text-slate-600 hover:text-slate-900"
            >
              Sign In
            </Button>
            <Button
              onClick={onSignUpClick}
              data-testid="nav-signup"
              className="bg-gradient-to-r from-blue-600 to-green-600 text-white hover:from-blue-700 hover:to-green-700 transform hover:scale-105 transition-all"
            >
              Get Started
            </Button>
          </div>
        </div>
      </div>
    </nav>
  );
};

export default Navigation;
