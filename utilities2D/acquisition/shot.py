import numpy as np


class Shot2D:
    """Class representing a shot configuration : a SourceSet of 1 Source and a ReceiverSet

    Attributes
    ----------
        source :
            Source object
        receivers :
            ReceiverSet object
        flag :
            A flag to say if the shot configuration has been simulated
            "Undone", "In Progress", "Done"
        id : str
            Number identification
        mesh : Mesh object
            Mesh of the problem
    """
    def __init__(self,
                 source_set=None,
                 receiver_set=None,
                 shot_id=None):
        """ Constructor of Shot

        Parameters
        ----------
            source_set : SourceSet, optional
                Set of Sources \
            receiver_set : ReceiverSet, optional
                Set of receivers
            shot_id : str
                Number identification
        """
        if source_set is None:
            source_set = SourceSet2D()
        else:
            assert isinstance(source_set, SourceSet2D), "SourceSet instance expected for `source_set` argument"
        self.sources = source_set

        if receiver_set is None:
            receiver_set = ReceiverSet2D()
        else:
            assert isinstance(receiver_set, ReceiverSet2D), "ReceiverSet instance expected for `receiver_set` argument"
        self.receivers = receiver_set

        self.flag = "Undone"
        self.dt = None
        self.id = shot_id
        self.mesh = None


    def __eq__(self, other):
        if isinstance(self, other.__class__):
            if self.sources == other.sources and self.receivers == other.receivers:
                return True
            
        return False


    def __repr__(self):
        return 'Source position : \n'+str(self.sources) +' \n\n' + 'Receivers positions : \n' + str(self.receivers) + '\n\n'


    def get_source_list(self):
        """
        Return the list of all sources in the Shot configuration

        Returns
        --------
            list of Source
                list of all the sources
        """
        return self.sources.get_list()


    def get_source_coords(self):
        """
        Return the list of all sources coordinates in the Shot configuration

        Returns
        --------
            list of list
                list of all the sources coordinates
        """
        return self.sources.get_source_coords()


    def get_receiver_list(self):
        """
        Return the list of all receivers in the Shot configuration

        Returns
        --------
            list of Receiver
                list of all the sources
        """
        return self.receivers.get_list()


    def get_receiver_coords(self):
        """
        Return the list of all receivers coordinates in the Shot configuration

        Returns
        --------
            list of list
                list of all the receivers coordinates
        """
        return self.receivers.get_receiver_coords()


class ShotPoint2D:
    """
    Class defining the methods common to shot points (Source or Receiver)

    Attributes
    -----------
        coords : list of float
            Coordinates of the shot point
    """
    def __init__(self, x, y):
        """
        Parameters
        -----------
            x : str, int or float
                x coordinate
            y : str, int or float
                y coordinate
        """
        self.update_position(x, y)


    def __str__(self):
        return f'Position of Shot point : {self.coords}'


    def __repr__(self):
        return f'ShotPoint({self.coords[0]}, {self.coords[1]})'


    def __eq__(self, other):
        if isinstance(self, other.__class__):
            if self.coords == other.coords:
                return True
            
        return False


    def update_coordinate(self, coord, value):
        """
        Update one of the coordinates

        Parameters
        -----------
            coord : int
                Which coordinate to update \
                Choices are 0, 1
            value : float or int
                New value
        """
        assert coord in (0, 1), "coord can only be 0 (x) or 1 (y)"
        assert isinstance(value, float) or isinstance(value, int)

        self.coords[coord] = value


    def get_position(self):
        """
        Return the position coordinates

        Returns
        -----------
            list
                Coordinates    
        """
        return self.coords
    

    def update_position(self, x, y):
        """
        Update all the coordinates

        Parameters
        -----------
            coords : list or array of len 2
                New coordinates
        """
        assert all(str(c).replace(".", "", 1).isdigit() or isinstance(c, float) or isinstance(c, int) for c in (x,y)), "Only numeric values are accepted"

        self.coords = [float(c) for c in (x, y)]


    def x(self):
        """
        Get the x position

        Returns
        --------
            float
                X coordinate
        """
        return self.coords[0]


    def y(self):
        """
        Get the y position

        Returns
        --------
            float
                Y coordinate
        """
        return self.coords[1]


    def is_in_bounds(self, bounds):
        """
        Check if the receiver is in the bounds
        
        Parameters
        -----------
            bounds : list or array of len 4
                Bounds of format \
                (xmin, xmax, ymin, ymax)
        
        Returns
        --------
            bool
                True if receiver is in bounds, False otherwise
        """
        if (self.x() >= bounds[0] and self.x() <= bounds[1] \
        and self.y() >= bounds[2] and self.y() <= bounds[3]):

            return True
        else:
            return False


class Receiver2D(ShotPoint2D):
    """A class representing a receiver

    Attributes
    ----------
        coords :
            Coordinates of the receiver
    """
    def __init__(self, x, y):
        """Constructor for the receiver

        Parameters
        ----------
            pos : len 2 array-like
                Coordinates for the receiver
        """
        super().__init__(x, y)


    def __str__(self):
        return f'Position of Receiver : {self.coords}'


    def __repr__(self):
        return f'Receiver({self.coords[0]}, {self.coords[1]})'


class Source2D(ShotPoint2D):
    """A class representing a point source

    Attributes
    ----------
        coords : list of float
            Coordinates of the source
    """
    def __init__(self, x, y):
        """Constructor for the point source

        Parameters
        ----------
            coords : list of float
                Coordinates for the point source
        """
        super().__init__(x, y)


    def __str__(self):
        return f'Position of Source : {self.coords}'


    def __repr__(self):
        return f'Source({self.coords[0]}, {self.coords[1]})'



class ShotPointSet2D:
    """
    Class defining methods for sets of shot points

    Attributes
    -----------
        list : list
            List of ShotPoint
        number : int
            Number of ShotPoint in the set
    """
    def __init__(self, shot_point_list=None):
        """
        Parameters
        -----------
            shot_point_list : list
                List of ShotPoint \
                Default is None
        """
        self.update_list(shot_point_list)

    def __eq__(self, other):
        if isinstance(self, other.__class__):
            if self.number == other.number:
                for sp1 in self.list:
                    if self.list.count(sp1) != other.list.count(sp1):
                        return False
                return True
            
        return False


    def get_list(self):
        """
        Return the list of Shot points in the set

        Returns
        --------
            list
                List of Shot Points
        """
        return self.list
    

    def update_list(self, new_list=None):
        """
        Update the full list with a new one

        Parameters
        -----------
            new_list : list
                New shot points set \
                Default is empty list (reset)
        """
        if new_list is None:
            self.list = []
        else:
            assert (isinstance(new_list, list) or isinstance(new_list, tuple))
            assert all(isinstance(sp, ShotPoint2D) for sp in new_list), "`shot_point_list` should only contain `ShotPoint2D` instances"

            self.list = list(new_list)

        self.number = len(self.list)


    def append(self, shot_point=None):
        """
        Append a new shot point to the set

        Parameters
        -----------
            shot_point : ShotPoint2D
                Element to be added
        """
        if shot_point is not None:
            assert isinstance(shot_point, ShotPoint2D), "Can only add a `ShotPoint2D` object to the set"

            self.list.append(shot_point)
            self.number += 1


    def append_set(self, shot_point_set):
        """
        Append a list or a set of Shot Points to the existing one

        Parameters
        -----------
            shot_point_set : list or ShotPointSet
                Set of shot points to be added
        """
        if isinstance(shot_point_set, list):
            shot_point_list = shot_point_set
        elif isinstance(shot_point_set, ShotPointSet2D):
            shot_point_list = shot_point_set.get_list()
        else:
            raise TypeError("Only Sets and list objects are acceptable")
        
        for shot_point in shot_point_list:
            self.append(shot_point)
 

    
class ReceiverSet2D(ShotPointSet2D):
    """
    Class representing a set receiver

    Attributes
    ----------
        list : list
            List of Receivers
        number : int
            Number of Receivers
    """
    def __init__(self, receiver_list=None):
        """Constructor for the receiver set

        Parameters
        ----------
            receiver_list : list of Receiver
                List of Receiver
        """
        super().__init__(receiver_list)


    def __repr__(self):
        """TODO: TEST THIS. Not sure it works"""
        """String representation of the receiver set"""
        if self.number >= 10:
            return str(self.list[0:4])[:-1] + '...' + '\n' + str(self.list[-4:])[1:]
        else:
            return str(self.list)


    def keep_receivers_within_bounds(self, bounds):
        """
        Filter the list to keep only the ones in the given bounds

        Parameters
        -----------
            bounds : list or array of len 4
                Bounds of format \
                (xmin, xmax, ymin, ymax)
        """
        new_list = []

        for receiver in self.list:
            if receiver.is_in_bounds(bounds):
                new_list.append(receiver)

        self.update_list(new_list)


    def append(self, receiver):
        """
        Append a new receiver to the receiver set

        Parameters
        ----------
            receiver : Receiver
                Receiver to be added
        """
        assert isinstance(receiver, Receiver2D)
        super().append(receiver)


    def get_receiver(self, i):
        """
        Get a specific receiver from the set with its index

        Parameters
        -----------
            i : int
                Index of the receiver requested
        """
        if len(self.list) - 1 >= i:
            return self.list[i]
        else:
            raise IndexError("The receiver set is smaller than the index requested")


    def get_receiver_coords(self):
        """
        Get the coordinates of all the receivers

        Returns
        --------
            receiver_coords : list of list of floats
                List of all the receivers positions
        """
        receiver_coords = [receiver.coords for receiver in self.get_list()]
        return receiver_coords



class SourceSet2D(ShotPointSet2D):
    """
    Class representing a source set

    Attributes
    ----------
        list :
            List of sources
        number :
            Number of sources
    """
    def __init__(self,
                 source_list=None):
        """Constructor for the source set

        Parameters
        ----------
            source_list : list of Source
                List of sources
        """
        super().__init__(source_list)


    def __repr__(self):
        """TODO: TEST THIS. Not sure it works"""
        """String representation of the source set"""
        if self.number >=10:
            return str(self.list[0:4])[:-1] + '...' + '\n' + str(self.list[-4:])[1:]
        else:
            return str(self.list)


    def append(self, source):
        """
        Append a new source to the source set

        Parameters
        ----------
            source : Source
                Source to be added
        """
        assert isinstance(source, Source2D)
        super().append(source)


    def get_source(self, i):
        """
        Get a specific source from the set with its index

        Parameters
        -----------
            i : int
                Index of the source requested
        """
        if len(self.list) - 1 >= i:
            return self.list[i]
        else:
            raise IndexError("The source set is smaller than the index requested")


    def get_source_coords(self):
        """
        Get the coordinates of all the sources

        Returns
        --------
            source_coords : list of list of float
                List of all the source positions
        """
        source_coords = [source.coords for source in self.get_list()]
        return source_coords


    def get_center(self):
        """
        Get the position of the center of the SourceSet
        
        Returns
        --------
            center : tuple or None
                Central position of the source set
        """
        center = None

        if self.number > 0:
            center = tuple(np.mean(np.array(self.get_source_coords()), axis=0))
        
        return center