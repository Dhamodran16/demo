import React from 'react';
import { Check } from 'lucide-react';

const BridgeSection: React.FC = () => {
  return (
    <section className="py-20 bg-white" id="bridge-section">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-16 items-center">
          <div className="animate-slide-up">
            <h2 className="text-4xl md:text-5xl font-bold text-slate-900 mb-6">
              Bridge the Gap Between 
              <span className="text-transparent bg-clip-text bg-gradient-to-r from-blue-600 to-green-600">
                {' '}Alumni & Students
              </span>
            </h2>
            <p className="text-lg text-slate-600 mb-8 leading-relaxed">
              Our platform creates meaningful connections that transcend graduation dates. Whether you're a student seeking guidance or an alumnus ready to mentor, Infranet provides the perfect environment for knowledge exchange and professional growth.
            </p>
            <div className="space-y-4">
              <div className="flex items-center space-x-3">
                <div className="w-8 h-8 bg-blue-500/20 rounded-full flex items-center justify-center">
                  <Check className="text-blue-600" size={16} />
                </div>
                <span className="text-slate-700 font-medium">Direct mentorship connections</span>
              </div>
              <div className="flex items-center space-x-3">
                <div className="w-8 h-8 bg-green-500/20 rounded-full flex items-center justify-center">
                  <Check className="text-green-600" size={16} />
                </div>
                <span className="text-slate-700 font-medium">Industry insights and career guidance</span>
              </div>
              <div className="flex items-center space-x-3">
                <div className="w-8 h-8 bg-orange-500/20 rounded-full flex items-center justify-center">
                  <Check className="text-orange-600" size={16} />
                </div>
                <span className="text-slate-700 font-medium">Networking events and opportunities</span>
              </div>
            </div>
          </div>
          <div className="relative animate-slide-up" style={{ animationDelay: '0.2s' }}>
            <img 
              src="https://images.unsplash.com/photo-1522202176988-66273c2fd55f?ixlib=rb-4.0.3&ixid=MnwxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8&auto=format&fit=crop&w=800&h=600" 
              alt="Alumni and students networking in a professional setting" 
              className="rounded-2xl shadow-2xl w-full" 
            />
            <div className="absolute -bottom-6 -left-6 w-24 h-24 bg-gradient-to-r from-blue-600 to-green-600 rounded-xl opacity-20"></div>
            <div className="absolute -top-6 -right-6 w-16 h-16 bg-gradient-to-r from-green-600 to-orange-600 rounded-xl opacity-20"></div>
          </div>
        </div>
      </div>
    </section>
  );
};

export default BridgeSection;
