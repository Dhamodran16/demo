import React from 'react';
import { Button } from '@/components/ui/button';
import { GraduationCap, Briefcase, Settings, Check } from 'lucide-react';

interface JourneySectionProps {
  onUserTypeClick: (userType: 'student' | 'alumni' | 'admin') => void;
}

const JourneySection: React.FC<JourneySectionProps> = ({ onUserTypeClick }) => {
  return (
    <section className="py-20 bg-gradient-to-br from-slate-50 to-slate-100">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center mb-16 animate-fade-in">
          <h2 className="text-4xl md:text-5xl font-bold text-slate-900 mb-6">
            Choose Your Journey
          </h2>
          <p className="text-xl text-slate-600 max-w-3xl mx-auto">
            Whether you're a student, alumni, or administrator, Infranet provides tailored experiences to meet your unique needs and goals.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          {/* Student Card */}
          <div className="student-card rounded-2xl p-8 border hover:shadow-xl transition-all duration-300 transform hover:-translate-y-2 animate-slide-up">
            <div className="w-16 h-16 bg-blue-600 rounded-xl flex items-center justify-center mb-6">
              <GraduationCap className="text-white" size={24} />
            </div>
            <h3 className="text-2xl font-bold text-slate-900 mb-4">For Students</h3>
            <ul className="space-y-3 mb-8">
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Connect with successful alumni in your field</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Ask questions and get expert answers</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Discover internship and job opportunities</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Build your professional network early</span>
              </li>
            </ul>
            <Button
              onClick={() => onUserTypeClick('student')}
              data-testid="signin-student"
              className="w-full bg-blue-600 text-white py-3 px-6 hover:bg-blue-700 transform hover:scale-105 transition-all"
            >
              Sign in as Student
            </Button>
          </div>

          {/* Alumni Card */}
          <div className="alumni-card rounded-2xl p-8 border hover:shadow-xl transition-all duration-300 transform hover:-translate-y-2 animate-slide-up" style={{ animationDelay: '0.1s' }}>
            <div className="w-16 h-16 bg-green-600 rounded-xl flex items-center justify-center mb-6">
              <Briefcase className="text-white" size={24} />
            </div>
            <h3 className="text-2xl font-bold text-slate-900 mb-4">For Alumni</h3>
            <ul className="space-y-3 mb-8">
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Mentor the next generation of professionals</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Share your expertise and experiences</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Post job openings and recruit talents</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Expand your professional network</span>
              </li>
            </ul>
            <Button
              onClick={() => onUserTypeClick('alumni')}
              data-testid="signin-alumni"
              className="w-full bg-green-600 text-white py-3 px-6 hover:bg-green-700 transform hover:scale-105 transition-all"
            >
              Sign in as Alumni
            </Button>
          </div>

          {/* Admin Card */}
          <div className="admin-card rounded-2xl p-8 border hover:shadow-xl transition-all duration-300 transform hover:-translate-y-2 animate-slide-up" style={{ animationDelay: '0.2s' }}>
            <div className="w-16 h-16 bg-orange-600 rounded-xl flex items-center justify-center mb-6">
              <Settings className="text-white" size={24} />
            </div>
            <h3 className="text-2xl font-bold text-slate-900 mb-4">For Administrators</h3>
            <ul className="space-y-3 mb-8">
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Manage user registrations and profiles</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Monitor platform activity and analytics</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Moderate content and ensure quality</span>
              </li>
              <li className="flex items-center space-x-3">
                <Check className="text-green-600" size={16} />
                <span className="text-slate-700">Generate engagement reports</span>
              </li>
            </ul>
            <Button
              onClick={() => onUserTypeClick('admin')}
              data-testid="signin-admin"
              className="w-full bg-orange-600 text-white py-3 px-6 hover:bg-orange-700 transform hover:scale-105 transition-all"
            >
              Sign in as Administrator
            </Button>
          </div>
        </div>
      </div>
    </section>
  );
};

export default JourneySection;
