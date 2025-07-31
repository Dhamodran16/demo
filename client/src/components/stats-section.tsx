import React from 'react';

const StatsSection: React.FC = () => {
  const stats = [
    { number: '2,500+', label: 'Active Students' },
    { number: '1,200+', label: 'Alumni Mentors' },
    { number: '850+', label: 'Successful Connections' },
    { number: '95%', label: 'Satisfaction Rate' }
  ];

  return (
    <section className="py-20 stats-bg">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center mb-12">
          <h2 className="text-4xl font-bold text-white mb-4">Join Our Growing Community</h2>
          <p className="text-xl text-blue-100">Connecting students and alumni across industries</p>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
          {stats.map((stat, index) => (
            <div key={index} className="text-center">
              <div className="text-4xl md:text-5xl font-bold text-white mb-2" data-testid={`stat-${index}`}>
                {stat.number}
              </div>
              <div className="text-blue-100">{stat.label}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};

export default StatsSection;
