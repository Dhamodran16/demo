import React, { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { useForm } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { z } from 'zod';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import { Label } from '@/components/ui/label';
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
  User,
  Edit,
  MapPin,
  Calendar,
  Briefcase,
  GraduationCap,
  Link as LinkIcon,
  Mail,
  Award,
  Building,
  Heart,
  MessageCircle,
  Settings,
  X,
  Plus
} from 'lucide-react';
import { queryClient, apiRequest } from '@/lib/queryClient';
import { useToast } from '@/hooks/use-toast';
import DashboardLayout from '@/components/dashboard/layout';

const profileSchema = z.object({
  department: z.string().optional(),
  graduationYear: z.number().optional(),
  degree: z.string().optional(),
  currentCompany: z.string().optional(),
  position: z.string().optional(),
  bio: z.string().max(500, 'Bio must be less than 500 characters').optional(),
  skills: z.array(z.string()).max(20, 'Maximum 20 skills allowed'),
  linkedin: z.string().url('Invalid LinkedIn URL').optional().or(z.literal('')),
  isPlaced: z.boolean().optional(),
});

type ProfileData = z.infer<typeof profileSchema>;

const ProfilePage: React.FC = () => {
  const { user } = useAuth();
  const { toast } = useToast();
  const [isEditing, setIsEditing] = useState(false);
  const [currentSkill, setCurrentSkill] = useState('');
  const [activeTab, setActiveTab] = useState('overview');

  // Fetch user profile
  const profileQuery = useQuery({
    queryKey: ['/api/profile'],
    enabled: !!user,
  });

  // Fetch user posts
  const userPostsQuery = useQuery({
    queryKey: ['/api/posts', 'my'],
    enabled: !!user,
  });

  const form = useForm<ProfileData>({
    resolver: zodResolver(profileSchema),
    defaultValues: {
      department: '',
      graduationYear: undefined,
      degree: '',
      currentCompany: '',
      position: '',
      bio: '',
      skills: [],
      linkedin: '',
      isPlaced: false,
    }
  });

  // Initialize form with profile data
  React.useEffect(() => {
    if (profileQuery.data) {
      const profile = profileQuery.data;
      form.reset({
        department: profile.department || '',
        graduationYear: profile.graduationYear || undefined,
        degree: profile.degree || '',
        currentCompany: profile.currentCompany || '',
        position: profile.position || '',
        bio: profile.bio || '',
        skills: profile.skills || [],
        linkedin: profile.linkedin || '',
        isPlaced: profile.isPlaced || false,
      });
    }
  }, [profileQuery.data, form]);

  // Update profile mutation
  const updateProfileMutation = useMutation({
    mutationFn: async (data: ProfileData) => {
      const method = profileQuery.data ? 'PUT' : 'POST';
      return apiRequest(method, '/api/profile', data);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['/api/profile'] });
      setIsEditing(false);
      toast({
        title: "Success",
        description: "Profile updated successfully!",
      });
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to update profile",
        variant: "destructive",
      });
    }
  });

  const handleSubmit = (data: ProfileData) => {
    updateProfileMutation.mutate(data);
  };

  const addSkill = () => {
    const skill = currentSkill.trim();
    if (skill && !form.getValues('skills').includes(skill) && form.getValues('skills').length < 20) {
      form.setValue('skills', [...form.getValues('skills'), skill]);
      setCurrentSkill('');
    }
  };

  const removeSkill = (skillToRemove: string) => {
    form.setValue('skills', form.getValues('skills').filter(skill => skill !== skillToRemove));
  };

  const getUserTypeColor = () => {
    switch (user?.userType) {
      case 'student': return 'from-blue-600 to-blue-700';
      case 'alumni': return 'from-green-600 to-green-700';
      case 'faculty': return 'from-orange-600 to-orange-700';
      default: return 'from-slate-600 to-slate-700';
    }
  };

  const getUserTypeLabel = () => {
    switch (user?.userType) {
      case 'student': return 'Student';
      case 'alumni': return 'Alumni';
      case 'faculty': return 'Faculty';
      default: return 'User';
    }
  };

  const profile = profileQuery.data;
  const userPosts = userPostsQuery.data || [];

  return (
    <DashboardLayout>
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Profile Header */}
        <Card>
          <CardContent className="p-6">
            <div className="flex flex-col lg:flex-row items-start lg:items-center space-y-4 lg:space-y-0 lg:space-x-6">
              <Avatar className="h-32 w-32">
                <AvatarImage src={user?.firstName ? `https://api.dicebear.com/7.x/initials/svg?seed=${user.firstName} ${user.lastName}` : undefined} />
                <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor()} text-white text-3xl`}>
                  {user?.firstName?.[0]}{user?.lastName?.[0]}
                </AvatarFallback>
              </Avatar>
              
              <div className="flex-1 space-y-4">
                <div>
                  <div className="flex items-center space-x-3 mb-2">
                    <h1 className="text-3xl font-bold text-slate-900">
                      {user?.firstName} {user?.lastName}
                    </h1>
                    <Badge className={`bg-${user?.userType === 'student' ? 'blue' : user?.userType === 'alumni' ? 'green' : 'orange'}-100 text-${user?.userType === 'student' ? 'blue' : user?.userType === 'alumni' ? 'green' : 'orange'}-800`}>
                      {getUserTypeLabel()}
                    </Badge>
                    {profile?.isPlaced && user?.userType === 'student' && (
                      <Badge className="bg-green-100 text-green-800">
                        Placed
                      </Badge>
                    )}
                  </div>
                  
                  <div className="space-y-2 text-slate-600">
                    <div className="flex items-center space-x-2">
                      <Mail size={16} />
                      <span>{user?.email}</span>
                    </div>
                    
                    {profile?.department && (
                      <div className="flex items-center space-x-2">
                        <GraduationCap size={16} />
                        <span>{profile.department}</span>
                        {profile.graduationYear && (
                          <span>• Class of {profile.graduationYear}</span>
                        )}
                      </div>
                    )}
                    
                    {profile?.currentCompany && (
                      <div className="flex items-center space-x-2">
                        <Building size={16} />
                        <span>{profile.position} at {profile.currentCompany}</span>
                      </div>
                    )}
                    
                    {profile?.linkedin && (
                      <div className="flex items-center space-x-2">
                        <LinkIcon size={16} />
                        <a href={profile.linkedin} target="_blank" rel="noopener noreferrer" className="text-blue-600 hover:underline">
                          LinkedIn Profile
                        </a>
                      </div>
                    )}
                  </div>
                </div>
                
                {profile?.bio && (
                  <p className="text-slate-700 leading-relaxed">{profile.bio}</p>
                )}
                
                {profile?.skills && profile.skills.length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {profile.skills.map((skill, index) => (
                      <Badge key={index} variant="secondary">
                        {skill}
                      </Badge>
                    ))}
                  </div>
                )}
              </div>
              
              <div className="flex flex-col space-y-2">
                <Button
                  onClick={() => setIsEditing(!isEditing)}
                  className="bg-gradient-to-r from-blue-600 to-green-600 text-white hover:from-blue-700 hover:to-green-700"
                  data-testid="edit-profile"
                >
                  <Edit className="mr-2" size={16} />
                  {isEditing ? 'Cancel' : 'Edit Profile'}
                </Button>
                <Button variant="outline" data-testid="profile-settings">
                  <Settings className="mr-2" size={16} />
                  Settings
                </Button>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Edit Profile Form */}
        {isEditing && (
          <Card>
            <CardHeader>
              <CardTitle>Edit Profile</CardTitle>
            </CardHeader>
            <CardContent>
              <form onSubmit={form.handleSubmit(handleSubmit)} className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <Label htmlFor="department">Department</Label>
                    <Select
                      value={form.watch('department')}
                      onValueChange={(value) => form.setValue('department', value)}
                    >
                      <SelectTrigger className="mt-2" data-testid="department-select">
                        <SelectValue placeholder="Select department" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="Computer Science">Computer Science</SelectItem>
                        <SelectItem value="Electronics">Electronics</SelectItem>
                        <SelectItem value="Mechanical">Mechanical</SelectItem>
                        <SelectItem value="Civil">Civil</SelectItem>
                        <SelectItem value="Electrical">Electrical</SelectItem>
                        <SelectItem value="Information Technology">Information Technology</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  
                  <div>
                    <Label htmlFor="graduationYear">Graduation Year</Label>
                    <Input
                      id="graduationYear"
                      type="number"
                      {...form.register('graduationYear', { valueAsNumber: true })}
                      placeholder="2024"
                      className="mt-2"
                      data-testid="graduation-year"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <Label htmlFor="degree">Degree</Label>
                    <Input
                      id="degree"
                      {...form.register('degree')}
                      placeholder="B.E. Computer Science"
                      className="mt-2"
                      data-testid="degree"
                    />
                  </div>
                  
                  {user?.userType === 'student' && (
                    <div className="flex items-center space-x-2 mt-8">
                      <input
                        type="checkbox"
                        id="isPlaced"
                        checked={form.watch('isPlaced')}
                        onChange={(e) => form.setValue('isPlaced', e.target.checked)}
                        className="rounded border-slate-300"
                        data-testid="is-placed"
                      />
                      <Label htmlFor="isPlaced">I am placed</Label>
                    </div>
                  )}
                </div>

                {(user?.userType === 'alumni' || user?.userType === 'faculty' || form.watch('isPlaced')) && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                      <Label htmlFor="currentCompany">Current Company</Label>
                      <Input
                        id="currentCompany"
                        {...form.register('currentCompany')}
                        placeholder="Google, Microsoft, etc."
                        className="mt-2"
                        data-testid="current-company"
                      />
                    </div>
                    
                    <div>
                      <Label htmlFor="position">Position</Label>
                      <Input
                        id="position"
                        {...form.register('position')}
                        placeholder="Software Engineer, Intern, etc."
                        className="mt-2"
                        data-testid="position"
                      />
                    </div>
                  </div>
                )}

                <div>
                  <Label htmlFor="bio">Bio</Label>
                  <Textarea
                    id="bio"
                    {...form.register('bio')}
                    placeholder="Tell us about yourself, your interests, and goals..."
                    rows={4}
                    className="mt-2"
                    data-testid="bio"
                  />
                  {form.formState.errors.bio && (
                    <p className="text-red-500 text-sm mt-1">{form.formState.errors.bio.message}</p>
                  )}
                </div>

                <div>
                  <Label htmlFor="linkedin">LinkedIn Profile (Optional)</Label>
                  <Input
                    id="linkedin"
                    {...form.register('linkedin')}
                    placeholder="https://linkedin.com/in/yourprofile"
                    className="mt-2"
                    data-testid="linkedin"
                  />
                  {form.formState.errors.linkedin && (
                    <p className="text-red-500 text-sm mt-1">{form.formState.errors.linkedin.message}</p>
                  )}
                </div>

                <div>
                  <Label>Skills</Label>
                  <div className="mt-2 space-y-2">
                    <div className="flex space-x-2">
                      <Input
                        value={currentSkill}
                        onChange={(e) => setCurrentSkill(e.target.value)}
                        placeholder="Add a skill..."
                        onKeyPress={(e) => e.key === 'Enter' && (e.preventDefault(), addSkill())}
                        data-testid="skill-input"
                      />
                      <Button
                        type="button"
                        onClick={addSkill}
                        disabled={!currentSkill.trim() || form.getValues('skills').length >= 20}
                      >
                        <Plus size={16} />
                      </Button>
                    </div>
                    {form.getValues('skills').length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {form.getValues('skills').map((skill) => (
                          <Badge key={skill} variant="secondary" className="flex items-center space-x-1">
                            <span>{skill}</span>
                            <button
                              type="button"
                              onClick={() => removeSkill(skill)}
                              className="ml-1 hover:text-red-600"
                            >
                              <X size={12} />
                            </button>
                          </Badge>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                <div className="flex justify-end space-x-2">
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => setIsEditing(false)}
                  >
                    Cancel
                  </Button>
                  <Button
                    type="submit"
                    disabled={updateProfileMutation.isPending}
                    className="bg-gradient-to-r from-blue-600 to-green-600 text-white hover:from-blue-700 hover:to-green-700"
                    data-testid="save-profile"
                  >
                    {updateProfileMutation.isPending ? 'Saving...' : 'Save Profile'}
                  </Button>
                </div>
              </form>
            </CardContent>
          </Card>
        )}

        {/* Profile Tabs */}
        <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="overview" data-testid="tab-overview">Overview</TabsTrigger>
            <TabsTrigger value="posts" data-testid="tab-posts">Posts</TabsTrigger>
            <TabsTrigger value="activity" data-testid="tab-activity">Activity</TabsTrigger>
          </TabsList>

          <TabsContent value="overview" className="mt-6">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <Card>
                <CardHeader>
                  <CardTitle className="text-lg">Stats</CardTitle>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="flex justify-between">
                    <span className="text-slate-600">Posts</span>
                    <span className="font-semibold">{userPosts.length}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Connections</span>
                    <span className="font-semibold">0</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Profile Views</span>
                    <span className="font-semibold">0</span>
                  </div>
                </CardContent>
              </Card>

              <Card className="md:col-span-2">
                <CardHeader>
                  <CardTitle className="text-lg">Recent Activity</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-center py-8">
                    <Award className="mx-auto h-12 w-12 text-slate-400 mb-4" />
                    <p className="text-slate-600">No recent activity</p>
                  </div>
                </CardContent>
              </Card>
            </div>
          </TabsContent>

          <TabsContent value="posts" className="mt-6">
            <Card>
              <CardHeader>
                <CardTitle className="text-lg">My Posts ({userPosts.length})</CardTitle>
              </CardHeader>
              <CardContent>
                {userPosts.length === 0 ? (
                  <div className="text-center py-12">
                    <MessageCircle className="mx-auto h-16 w-16 text-slate-400 mb-4" />
                    <h3 className="text-lg font-semibold text-slate-900 mb-2">No posts yet</h3>
                    <p className="text-slate-600 mb-6">
                      {user?.userType === 'student' 
                        ? "You can't create posts as a student, but you can engage with posts from alumni and faculty."
                        : "Share your knowledge and experiences with the community."
                      }
                    </p>
                    {user?.userType !== 'student' && (
                      <Button className="bg-gradient-to-r from-blue-600 to-green-600 text-white">
                        Create Your First Post
                      </Button>
                    )}
                  </div>
                ) : (
                  <div className="space-y-4">
                    {userPosts.map((post: any) => (
                      <div key={post.id} className="border-l-4 border-blue-600 pl-4 py-2">
                        <h4 className="font-medium text-slate-900">{post.title}</h4>
                        <div className="flex items-center space-x-4 text-sm text-slate-600 mt-1">
                          <span>{post.type}</span>
                          <span>{new Date(post.createdAt).toLocaleDateString()}</span>
                          <div className="flex items-center space-x-1">
                            <Heart size={14} />
                            <span>{post.likes || 0}</span>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="activity" className="mt-6">
            <Card>
              <CardHeader>
                <CardTitle className="text-lg">Activity Feed</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-center py-12">
                  <Calendar className="mx-auto h-16 w-16 text-slate-400 mb-4" />
                  <h3 className="text-lg font-semibold text-slate-900 mb-2">No activity yet</h3>
                  <p className="text-slate-600">
                    Your likes, comments, and interactions will appear here.
                  </p>
                </div>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>
      </div>
    </DashboardLayout>
  );
};

export default ProfilePage;