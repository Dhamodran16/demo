import React, { useState } from 'react';
import { useLocation } from 'wouter';
import Navigation from '@/components/navigation';
import HeroSection from '@/components/hero-section';
import BridgeSection from '@/components/bridge-section';
import JourneySection from '@/components/journey-section';
import FeaturesSection from '@/components/features-section';
import StatsSection from '@/components/stats-section';
import Footer from '@/components/footer';

const Landing: React.FC = () => {
  const [, setLocation] = useLocation();

  const handleSignInClick = () => {
    setLocation('/auth/signin');
  };

  const handleSignUpClick = () => {
    setLocation('/auth/signup');
  };

  const handleUserTypeClick = (userType: 'student' | 'alumni' | 'admin') => {
    setLocation(`/auth/signin?userType=${userType}`);
  };

  const handleLearnMoreClick = () => {
    const bridgeSection = document.getElementById('bridge-section');
    bridgeSection?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen">
      <Navigation 
        onSignInClick={handleSignInClick}
        onSignUpClick={handleSignUpClick}
      />
      <HeroSection 
        onSignUpClick={handleSignUpClick}
        onLearnMoreClick={handleLearnMoreClick}
      />
      <BridgeSection />
      <JourneySection onUserTypeClick={handleUserTypeClick} />
      <FeaturesSection />
      <StatsSection />
      <Footer />
    </div>
  );
};

export default Landing;
