import React from 'react';
import { MessageCircle, Handshake, Briefcase, Calendar, TrendingUp, Shield } from 'lucide-react';

const FeaturesSection: React.FC = () => {
  const features = [
    {
      icon: MessageCircle,
      title: 'Q&A Platform',
      description: 'Ask questions and get answers from experienced professionals in your field.',
      color: 'blue'
    },
    {
      icon: Handshake,
      title: 'Mentorship Matching',
      description: 'Connect with mentors based on your interests and career goals.',
      color: 'green'
    },
    {
      icon: Briefcase,
      title: 'Job Board',
      description: 'Discover internships and job opportunities posted by alumni and companies.',
      color: 'orange'
    },
    {
      icon: Calendar,
      title: 'Events Platform',
      description: 'Join networking events, workshops, and alumni meetups.',
      color: 'purple'
    },
    {
      icon: TrendingUp,
      title: 'Analytics Dashboard',
      description: 'Track your networking progress and engagement metrics.',
      color: 'pink'
    },
    {
      icon: Shield,
      title: 'Secure Platform',
      description: 'Verified alumni network with secure authentication and privacy controls.',
      color: 'indigo'
    }
  ];

  const getColorClasses = (color: string) => {
    const colorMap = {
      blue: 'bg-blue-500/20 text-blue-600',
      green: 'bg-green-500/20 text-green-600',
      orange: 'bg-orange-500/20 text-orange-600',
      purple: 'bg-purple-500/20 text-purple-600',
      pink: 'bg-pink-500/20 text-pink-600',
      indigo: 'bg-indigo-500/20 text-indigo-600'
    };
    return colorMap[color as keyof typeof colorMap] || 'bg-blue-500/20 text-blue-600';
  };

  return (
    <section className="py-20 bg-white">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center mb-16">
          <h2 className="text-4xl md:text-5xl font-bold text-slate-900 mb-6">
            Powerful Features for Every User
          </h2>
          <p className="text-xl text-slate-600 max-w-3xl mx-auto">
            Experience a comprehensive platform designed to facilitate meaningful connections and knowledge sharing.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
          {features.map((feature, index) => (
            <div 
              key={index}
              className="p-6 rounded-xl border border-slate-200 hover:border-slate-300 transition-all"
            >
              <div className={`w-12 h-12 ${getColorClasses(feature.color)} rounded-lg flex items-center justify-center mb-4`}>
                <feature.icon size={20} />
              </div>
              <h3 className="text-xl font-semibold text-slate-900 mb-3">{feature.title}</h3>
              <p className="text-slate-600">{feature.description}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};

export default FeaturesSection;
