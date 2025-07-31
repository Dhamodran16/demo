import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { 
  Search as SearchIcon, 
  Filter, 
  Users, 
  MapPin,
  Calendar,
  GraduationCap,
  Briefcase,
  UserPlus,
  MessageCircle,
  Building,
  Award
} from 'lucide-react';
import DashboardLayout from '@/components/dashboard/layout';

const SearchPage: React.FC = () => {
  const { user } = useAuth();
  const [searchQuery, setSearchQuery] = useState('');
  const [userTypeFilter, setUserTypeFilter] = useState('all');
  const [departmentFilter, setDepartmentFilter] = useState('all');
  const [yearFilter, setYearFilter] = useState('all');
  const [placementFilter, setPlacementFilter] = useState('all');

  // Get search query from URL if present
  React.useEffect(() => {
    const urlParams = new URLSearchParams(window.location.search);
    const query = urlParams.get('q');
    if (query) {
      setSearchQuery(query);
    }
  }, []);

  // Search users query
  const searchUsersQuery = useQuery({
    queryKey: ['/api/search/users', searchQuery, userTypeFilter, departmentFilter, yearFilter, placementFilter],
    enabled: !!user && searchQuery.length > 0,
  });

  // Mock data for demonstration
  const searchResults = {
    users: [
      {
        id: '1',
        firstName: 'Priya',
        lastName: 'Sharma',
        email: 'priya.22cse@kongu.edu',
        userType: 'student',
        department: 'Computer Science',
        graduationYear: 2024,
        currentCompany: null,
        position: null,
        isPlaced: false,
        skills: ['React', 'Python', 'Machine Learning'],
        bio: 'Passionate about AI and web development'
      },
      {
        id: '2',
        firstName: 'Rajesh',
        lastName: 'Kumar',
        email: 'rajesh.alumni@kongu.edu',
        userType: 'alumni',
        department: 'Computer Science',
        graduationYear: 2018,
        currentCompany: 'Google',
        position: 'Senior Software Engineer',
        isPlaced: true,
        skills: ['Java', 'Spring Boot', 'Microservices', 'AWS'],
        bio: 'Building scalable systems at Google. Love mentoring students!'
      },
      {
        id: '3',    
        firstName: 'Dr. Meera',
        lastName: 'Patel',
        email: 'meera.faculty@kongu.edu',
        userType: 'faculty',
        department: 'Computer Science',
        graduationYear: null,
        currentCompany: 'Kongu Engineering College',
        position: 'Professor',
        isPlaced: true,
        skills: ['Data Structures', 'Algorithms', 'Database Systems'],
        bio: 'Professor of Computer Science with 15+ years of experience'
      },
      {
        id: '4',
        firstName: 'Arun',
        lastName: 'Vishwanath',
        email: 'arun.20ece@kongu.edu',
        userType: 'student',
        department: 'Electronics',
        graduationYear: 2024,
        currentCompany: 'Intel',
        position: 'Intern',
        isPlaced: true,
        skills: ['VLSI', 'Embedded Systems', 'C++'],
        bio: 'Electronics enthusiast working on VLSI design'
      }
    ]
  };

  const getUserTypeColor = (userType: string) => {
    switch (userType) {
      case 'student': return 'from-blue-600 to-blue-700';
      case 'alumni': return 'from-green-600 to-green-700';
      case 'faculty': return 'from-orange-600 to-orange-700';
      default: return 'from-slate-600 to-slate-700';
    }
  };

  const getUserTypeIcon = (userType: string) => {
    switch (userType) {
      case 'student': return <GraduationCap size={16} />;
      case 'alumni': return <Briefcase size={16} />;
      case 'faculty': return <Award size={16} />;
      default: return <Users size={16} />;
    }
  };

  const canConnect = (targetUser: any) => {
    // Students can only connect with alumni and faculty
    if (user?.userType === 'student') {
      return targetUser.userType === 'alumni' || targetUser.userType === 'faculty';
    }
    // Alumni can connect with students and other alumni
    if (user?.userType === 'alumni') {
      return targetUser.userType === 'student' || targetUser.userType === 'alumni';
    }
    // Faculty can connect with anyone
    if (user?.userType === 'faculty') {
      return true;
    }
    return false;
  };

  const filteredUsers = searchResults.users.filter(userItem => {
    const matchesQuery = searchQuery === '' || 
      userItem.firstName.toLowerCase().includes(searchQuery.toLowerCase()) ||
      userItem.lastName.toLowerCase().includes(searchQuery.toLowerCase()) ||
      userItem.department.toLowerCase().includes(searchQuery.toLowerCase()) ||
      userItem.currentCompany?.toLowerCase().includes(searchQuery.toLowerCase()) ||
      userItem.skills.some(skill => skill.toLowerCase().includes(searchQuery.toLowerCase()));

    const matchesUserType = userTypeFilter === 'all' || userItem.userType === userTypeFilter;
    const matchesDepartment = departmentFilter === 'all' || userItem.department === departmentFilter;
    const matchesYear = yearFilter === 'all' || 
      (userItem.graduationYear && userItem.graduationYear.toString() === yearFilter);
    const matchesPlacement = placementFilter === 'all' || 
      (placementFilter === 'placed' && userItem.isPlaced) ||
      (placementFilter === 'unplaced' && !userItem.isPlaced);

    return matchesQuery && matchesUserType && matchesDepartment && matchesYear && matchesPlacement;
  });

  const UserCard = ({ userItem }: { userItem: any }) => (
    <Card className="hover:shadow-md transition-shadow" data-testid={`user-card-${userItem.id}`}>
      <CardContent className="p-6">
        <div className="flex items-start justify-between mb-4">
          <div className="flex items-start space-x-4">
            <Avatar className="h-16 w-16">
              <AvatarImage src={`https://api.dicebear.com/7.x/initials/svg?seed=${userItem.firstName} ${userItem.lastName}`} />
              <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(userItem.userType)} text-white text-lg`}>
                {userItem.firstName[0]}{userItem.lastName[0]}
              </AvatarFallback>
            </Avatar>
            <div className="flex-1">
              <div className="flex items-center space-x-2 mb-1">
                <h3 className="text-lg font-semibold text-slate-900">
                  {userItem.firstName} {userItem.lastName}
                </h3>
                <Badge className={`text-xs bg-${userItem.userType === 'student' ? 'blue' : userItem.userType === 'alumni' ? 'green' : 'orange'}-100 text-${userItem.userType === 'student' ? 'blue' : userItem.userType === 'alumni' ? 'green' : 'orange'}-800`}>
                  <div className="flex items-center space-x-1">
                    {getUserTypeIcon(userItem.userType)}
                    <span className="capitalize">{userItem.userType === 'faculty' ? 'Faculty' : userItem.userType}</span>
                  </div>
                </Badge>
                {userItem.isPlaced && userItem.userType === 'student' && (
                  <Badge variant="secondary" className="text-xs bg-green-100 text-green-800">
                    Placed
                  </Badge>
                )}
              </div>
              
              <div className="space-y-1 text-sm text-slate-600 mb-3">
                <div className="flex items-center space-x-2">
                  <GraduationCap size={14} />
                  <span>{userItem.department}</span>
                  {userItem.graduationYear && (
                    <span>• Class of {userItem.graduationYear}</span>
                  )}
                </div>
                
                {userItem.currentCompany && (
                  <div className="flex items-center space-x-2">
                    <Building size={14} />
                    <span>{userItem.position} at {userItem.currentCompany}</span>
                  </div>
                )}
              </div>

              {userItem.bio && (
                <p className="text-sm text-slate-700 mb-3">{userItem.bio}</p>
              )}

              {userItem.skills && userItem.skills.length > 0 && (
                <div className="flex flex-wrap gap-1 mb-3">
                  {userItem.skills.slice(0, 4).map((skill: string, index: number) => (
                    <Badge key={index} variant="outline" className="text-xs">
                      {skill}
                    </Badge>
                  ))}
                  {userItem.skills.length > 4 && (
                    <Badge variant="outline" className="text-xs">
                      +{userItem.skills.length - 4} more
                    </Badge>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="flex justify-between items-center">
          <div className="text-xs text-slate-500">
            {userItem.email}
          </div>
          <div className="flex space-x-2">
            {canConnect(userItem) && userItem.id !== user?.id && (
              <Button 
                size="sm" 
                className="bg-gradient-to-r from-blue-600 to-green-600 text-white hover:from-blue-700 hover:to-green-700"
                data-testid={`connect-${userItem.id}`}
              >
                <UserPlus className="mr-2" size={14} />
                Connect
              </Button>
            )}
            <Button 
              size="sm" 
              variant="outline"
              data-testid={`message-${userItem.id}`}
            >
              <MessageCircle className="mr-2" size={14} />
              Message
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  );

  return (
    <DashboardLayout>
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
          <div>
            <h1 className="text-3xl font-bold text-slate-900">Search</h1>
            <p className="text-slate-600">Find students, alumni, and faculty members</p>
          </div>
        </div>

        {/* Search and Filters */}
        <Card>
          <CardContent className="p-6 space-y-4">
            {/* Main Search */}
            <div className="relative">
              <SearchIcon className="absolute left-3 top-1/2 transform -translate-y-1/2 text-slate-400" size={20} />
              <Input
                type="text"
                placeholder="Search by name, department, company, skills..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-10 text-base"
                data-testid="search-input"
              />
            </div>

            {/* Advanced Filters */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
              <Select value={userTypeFilter} onValueChange={setUserTypeFilter}>
                <SelectTrigger data-testid="usertype-filter">
                  <SelectValue placeholder="User Type" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">All Users</SelectItem>
                  <SelectItem value="student">Students</SelectItem>
                  <SelectItem value="alumni">Alumni</SelectItem>
                  <SelectItem value="faculty">Faculty</SelectItem>
                </SelectContent>
              </Select>

              <Select value={departmentFilter} onValueChange={setDepartmentFilter}>
                <SelectTrigger data-testid="department-filter">
                  <SelectValue placeholder="Department" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">All Departments</SelectItem>
                  <SelectItem value="Computer Science">Computer Science</SelectItem>
                  <SelectItem value="Electronics">Electronics</SelectItem>
                  <SelectItem value="Mechanical">Mechanical</SelectItem>
                  <SelectItem value="Civil">Civil</SelectItem>
                  <SelectItem value="Electrical">Electrical</SelectItem>
                </SelectContent>
              </Select>

              <Select value={yearFilter} onValueChange={setYearFilter}>
                <SelectTrigger data-testid="year-filter">
                  <SelectValue placeholder="Year" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">All Years</SelectItem>
                  <SelectItem value="2024">2024</SelectItem>
                  <SelectItem value="2023">2023</SelectItem>
                  <SelectItem value="2022">2022</SelectItem>
                  <SelectItem value="2021">2021</SelectItem>
                  <SelectItem value="2020">2020</SelectItem>
                </SelectContent>
              </Select>

              <Select value={placementFilter} onValueChange={setPlacementFilter}>
                <SelectTrigger data-testid="placement-filter">
                  <SelectValue placeholder="Placement" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">All</SelectItem>
                  <SelectItem value="placed">Placed</SelectItem>
                  <SelectItem value="unplaced">Seeking Opportunities</SelectItem>
                </SelectContent>
              </Select>

              <Button 
                variant="outline" 
                onClick={() => {
                  setSearchQuery('');
                  setUserTypeFilter('all');
                  setDepartmentFilter('all');
                  setYearFilter('all');
                  setPlacementFilter('all');
                }}
                data-testid="clear-filters"
              >
                <Filter className="mr-2" size={16} />
                Clear
              </Button>
            </div>
          </CardContent>
        </Card>

        {/* Search Results */}
        {searchQuery ? (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xl font-semibold text-slate-900">
                Search Results ({filteredUsers.length})
              </h2>
              <Badge variant="secondary">
                {filteredUsers.length} users found
              </Badge>
            </div>

            {filteredUsers.length === 0 ? (
              <Card>
                <CardContent className="p-12 text-center">
                  <SearchIcon className="mx-auto h-16 w-16 text-slate-400 mb-4" />
                  <h3 className="text-lg font-semibold text-slate-900 mb-2">No users found</h3>
                  <p className="text-slate-600">
                    Try adjusting your search terms or filters to find more results.
                  </p>
                </CardContent>
              </Card>
            ) : (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {filteredUsers.map((userItem) => (
                  <UserCard key={userItem.id} userItem={userItem} />
                ))}
              </div>
            )}
          </div>
        ) : (
          <Card>
            <CardContent className="p-12 text-center">
              <SearchIcon className="mx-auto h-16 w-16 text-slate-400 mb-4" />
              <h3 className="text-lg font-semibold text-slate-900 mb-2">Start your search</h3>
              <p className="text-slate-600 mb-6">
                Enter a name, department, company, or skill to find members of the community.
              </p>
              <div className="flex flex-wrap justify-center gap-2">
                <Badge variant="secondary" className="cursor-pointer" onClick={() => setSearchQuery('software engineer')}>
                  Software Engineer
                </Badge>
                <Badge variant="secondary" className="cursor-pointer" onClick={() => setSearchQuery('machine learning')}>
                  Machine Learning
                </Badge>
                <Badge variant="secondary" className="cursor-pointer" onClick={() => setSearchQuery('google')}>
                  Google
                </Badge>
                <Badge variant="secondary" className="cursor-pointer" onClick={() => setSearchQuery('internship')}>
                  Internship
                </Badge>
              </div>
            </CardContent>
          </Card>
        )}
      </div>
    </DashboardLayout>
  );
};

export default SearchPage;