import React from 'react';
import { Button } from '@/components/ui/button';
import { GraduationCap, Briefcase, Users } from 'lucide-react';

interface HeroSectionProps {
  onSignUpClick: () => void;
  onLearnMoreClick: () => void;
}

const HeroSection: React.FC<HeroSectionProps> = ({ onSignUpClick, onLearnMoreClick }) => {
  return (
    <section className="pt-16 min-h-screen hero-bg relative overflow-hidden">
      <div className="absolute inset-0 bg-grid-pattern opacity-5"></div>
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-20 pb-32 relative">
        <div className="text-center animate-fade-in">
          <h1 className="text-5xl md:text-7xl font-bold text-slate-900 mb-8 leading-tight">
            Connect. Learn. <br />
            <span className="animated-gradient bg-clip-text text-transparent">
              Grow Together
            </span>
          </h1>
          <p className="text-xl md:text-2xl text-slate-600 mb-12 max-w-3xl mx-auto leading-relaxed">
            Infranet bridges the gap between ambitious students and successful alumni, creating meaningful connections that drive career growth and knowledge sharing.
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center items-center">
            <Button
              onClick={onSignUpClick}
              data-testid="hero-signup"
              size="lg"
              className="bg-gradient-to-r from-blue-600 to-green-600 text-white px-8 py-4 text-lg hover:from-blue-700 hover:to-green-700 transform hover:scale-105 transition-all shadow-lg"
            >
              Join Infranet Today
            </Button>
            <Button
              variant="outline"
              onClick={onLearnMoreClick}
              data-testid="hero-learn"
              size="lg"
              className="text-slate-700 px-8 py-4 text-lg border-2 border-slate-300 hover:border-slate-400 transition-all"
            >
              Learn More
            </Button>
          </div>
        </div>
        
        {/* Floating Elements */}
        <div className="absolute top-32 left-10 animate-float">
          <div className="w-16 h-16 bg-blue-500/20 rounded-full flex items-center justify-center">
            <GraduationCap className="text-blue-600" size={24} />
          </div>
        </div>
        <div className="absolute top-40 right-20 animate-float" style={{ animationDelay: '1s' }}>
          <div className="w-20 h-20 bg-green-500/20 rounded-full flex items-center justify-center">
            <Briefcase className="text-green-600" size={24} />
          </div>
        </div>
        <div className="absolute bottom-40 left-1/4 animate-float" style={{ animationDelay: '2s' }}>
          <div className="w-12 h-12 bg-orange-500/20 rounded-full flex items-center justify-center">
            <Users className="text-orange-600" size={20} />
          </div>
        </div>
      </div>
    </section>
  );
};

export default HeroSection;
